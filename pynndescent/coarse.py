"""Coarse partitioning for out-of-core k-NN graph construction.

This module provides the pieces that split a large dataset into overlapping
("spilled") clusters small enough to build an in-memory k-NN graph on:

* :func:`emeans` fits coarse centroids with e-means ("e-means: outperforming
  k-means (in one-tenth the epochs)", arXiv 2611.09501): mini-batch
  k-means where every centroid is the ratio of exponential moving averages of
  per-batch counts and sums, with a cosine-annealed step and the paper's fitted
  laws for batch size and peak step.
* :func:`balance_offsets` tunes per-cluster offsets ``lam`` added to squared
  distances so that no cluster's *spilled* count exceeds a cap. Only clusters over
  the cap are pushed, which costs very little recall compared to full balancing.
* :func:`assign_top_s` assigns each row to its ``s`` smallest values of
  ``|x - c_j|**2 + lam_j`` (a power diagram), returning the margins used for
  optional spill trimming.
* :func:`certify` bounds, for each row, which clusters could hold one of its true
  neighbours given its current k-th neighbour distance.

All distances here are euclidean; cosine data must be L2-normalised first.
"""

import numpy as np
import numba

from pynndescent.utils import _check_count

FLOAT32_EPS = np.finfo(np.float32).eps


# ---------------------------------------------------------------------------
# small numba kernels
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _row_top_s(values, s):
    """Indices and values of the ``s`` smallest entries of each row (sorted), plus
    the ``(s+1)``-th smallest value (``inf`` when there are only ``s`` columns)."""
    return _row_top_s_offset(values, np.zeros(values.shape[1], dtype=np.float32), s)


@numba.njit(inline="always")
def _select_row(row, offsets, bi, bv):
    """Fill sorted scratch buffers, breaking ties by the first column."""
    w = len(bi)
    bi.fill(-1)
    bv.fill(np.inf)
    for j in range(len(row)):
        v = row[j] + offsets[j]
        if v < bv[w - 1]:
            pos = w - 1
            while pos > 0 and bv[pos - 1] > v:
                bv[pos] = bv[pos - 1]
                bi[pos] = bi[pos - 1]
                pos -= 1
            bv[pos] = v
            bi[pos] = j


@numba.njit(parallel=True, cache=True)
def _row_top_s_offset(values, offsets, s):
    """``_row_top_s`` of ``values + offsets[None, :]``, without forming the sum."""
    n, c = values.shape
    if s < 1 or s > c or offsets.shape[0] != c:
        raise ValueError("top-s selection needs 1 <= s <= column count and one offset per column")
    out_idx = np.empty((n, s), dtype=np.int32)
    out_val = np.empty((n, s), dtype=np.float32)
    next_val = np.empty(n, dtype=np.float32)
    w = min(s + 1, c)
    for i in numba.prange(n):
        bi = np.empty(w, dtype=np.int32)
        bv = np.empty(w, dtype=np.float32)
        _select_row(values[i], offsets, bi, bv)
        for t in range(s):
            out_idx[i, t] = bi[t]
            out_val[i, t] = bv[t]
        next_val[i] = bv[w - 1] if w > s else np.inf
    return out_idx, out_val, next_val


@numba.njit(parallel=True, cache=True)
def _top_s_counts(values, offsets, s, workers):
    """Count assignments without storing every row's labels, scores or gaps."""
    n, c = values.shape
    if s < 1 or s > c or offsets.shape[0] != c:
        raise ValueError("top-s selection needs 1 <= s <= column count and one offset per column")
    counts = np.zeros((workers, c), dtype=np.int64)
    chunk = (n + workers - 1) // workers
    for t in numba.prange(workers):
        bi = np.empty(s, dtype=np.int32)
        bv = np.empty(s, dtype=np.float32)
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            _select_row(values[i], offsets, bi, bv)
            for j in bi:
                if j >= 0:
                    counts[t, j] += 1
    return counts.sum(axis=0)


@numba.njit(parallel=True, cache=True)
def _cluster_sums_kernel(X, labels, k, n_threads):
    n, d = X.shape
    partial = np.zeros((n_threads, k, d), dtype=np.float64)
    chunk = (n + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        for i in range(t * chunk, min(n, (t + 1) * chunk)):
            j = labels[i]
            for f in range(d):
                partial[t, j, f] += X[i, f]
    out = np.zeros((k, d), dtype=np.float64)
    for t in range(n_threads):
        out += partial[t]
    return out


def _cluster_sums(X, labels, k):
    """Per-cluster row sums in float64."""
    return _cluster_sums_kernel(
        np.ascontiguousarray(X, dtype=np.float32),
        labels.astype(np.int64),
        k,
        numba.get_num_threads(),
    )


@numba.njit(cache=True)
def _bincount_2d(labels, n_clusters):
    counts = np.zeros(n_clusters, dtype=np.int64)
    for i in range(labels.shape[0]):
        for t in range(labels.shape[1]):
            j = labels[i, t]
            if j >= 0:
                counts[j] += 1
    return counts


@numba.njit(parallel=True, cache=True)
def _power_margins(values, labels, centroid_dists):
    """Margin of each assigned cluster beyond the first: the euclidean distance
    from the row to the power-diagram bisector between its first cluster and that
    cluster. ``values`` are the row's sorted power distances."""
    n, s = labels.shape
    out = np.zeros((n, s), dtype=np.float32)
    for i in numba.prange(n):
        p = labels[i, 0]
        for t in range(1, s):
            j = labels[i, t]
            denom = 2.0 * centroid_dists[p, j]
            if denom > 0:
                out[i, t] = (values[i, t] - values[i, 0]) / denom
            else:
                out[i, t] = 0.0
    return out


@numba.njit(parallel=True, cache=True)
def _certify_rows(values, labels, centroid_dists, kth_dist, max_report):
    """For each row, find clusters not in its assignment whose power cell may lie
    within ``kth_dist`` of the row.

    The cell of cluster ``j`` is contained in the half-space where ``j`` beats every
    assigned cluster ``l``, so its distance from ``x`` is at least
    ``max_l (v_j - v_l) / (2 |c_j - c_l|)``. A row is certified for ``j`` when that
    bound is at least ``kth_dist``.
    """
    n, c = values.shape
    s = labels.shape[1]
    n_bad = np.zeros(n, dtype=np.int32)
    worst = np.full((n, max_report), -1, dtype=np.int32)
    worst_ratio = np.full((n, max_report), np.inf, dtype=np.float32)
    for i in numba.prange(n):
        r = kth_dist[i]
        if not np.isfinite(r):
            r = np.float32(np.inf)
        for j in range(c):
            assigned = False
            for t in range(s):
                if labels[i, t] == j:
                    assigned = True
                    break
            if assigned:
                continue
            bound = 0.0
            for t in range(s):
                l = labels[i, t]
                if l < 0:
                    continue
                denom = 2.0 * centroid_dists[j, l]
                if denom > 0:
                    b = (values[i, j] - values[i, l]) / denom
                    if b > bound:
                        bound = b
            if bound < r:
                n_bad[i] += 1
                ratio = bound / r if r > 0 else 0.0
                if ratio < worst_ratio[i, max_report - 1]:
                    pos = max_report - 1
                    while pos > 0 and worst_ratio[i, pos - 1] > ratio:
                        worst_ratio[i, pos] = worst_ratio[i, pos - 1]
                        worst[i, pos] = worst[i, pos - 1]
                        pos -= 1
                    worst_ratio[i, pos] = ratio
                    worst[i, pos] = j
    return n_bad, worst


# ---------------------------------------------------------------------------
# distances to centroids
# ---------------------------------------------------------------------------


def power_values(X, centroids, centroid_sqnorms=None, offsets=None):
    """``|x - c_j|**2 + lam_j`` for every row of X and every centroid, as float32.

    Computed as ``|x|^2 - 2 x.c + |c|^2 + lam`` with one GEMM; clipped below at
    ``lam`` so rounding never produces negative squared distances.
    """
    X = np.asarray(X, dtype=np.float32)
    if centroid_sqnorms is None:
        centroid_sqnorms = np.einsum("ij,ij->i", centroids, centroids)
    vals = X @ centroids.T
    vals *= -2.0
    vals += centroid_sqnorms[None, :]
    vals += np.einsum("ij,ij->i", X, X)[:, None]
    np.maximum(vals, 0.0, out=vals)
    if offsets is not None:
        vals += offsets[None, :]
    return vals.astype(np.float32, copy=False)


def centroid_distance_matrix(centroids):
    sq = np.einsum("ij,ij->i", centroids, centroids)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (centroids @ centroids.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2).astype(np.float32)


# ---------------------------------------------------------------------------
# e-means
# ---------------------------------------------------------------------------


def emeans_batch_size(n_samples, n_clusters, n_epochs):
    """Batch-size law of the e-means paper (Eq. 7), rounded to a power of two."""
    b_c = 0.035 if n_samples <= 2_000_000 else 0.0044
    b = b_c * n_clusters**0.13 * n_samples**0.88 * n_epochs**0.81
    b = 2 ** int(round(np.log2(max(b, 1.0))))
    return int(max(min(b, n_samples), min(256, n_samples)))


def emeans_peak_step(n_samples, n_clusters, batch_size, n_epochs):
    """Peak step law of the e-means paper (Eq. 6)."""
    a = 0.824 * n_clusters**-0.46 * batch_size**0.90 * n_samples**-0.45
    a *= n_epochs**-0.11
    return float(min(a, 1.0))


def emeans(
    X,
    n_clusters,
    n_epochs=2,
    batch_size=None,
    peak_step=None,
    min_step_fraction=0.1,
    revival="mass",
    revival_every=5,
    revival_share=0.1,
    init="random",
    finalize="last_epoch",
    chunk_rows=None,
    random_state=None,
    verbose=False,
):
    """Fit centroids with e-means.

    Each centroid is ``S_j / N_j`` where ``N_j`` and ``S_j`` are exponential moving
    averages of the per-batch assignment counts and sums::

        N_j <- (1 - a) N_j + a n_j
        S_j <- (1 - a) S_j + a s_j

    with ``a`` following a cosine schedule from ``peak_step`` down to
    ``min_step_fraction * peak_step``. Every epoch is a fresh shuffle of X. The
    returned centroids are the means of each cluster's rows in the last epoch
    (falling back to the moving average for clusters with no rows).

    Parameters
    ----------
    X: array of shape (n_samples, n_features), or a row source
        Training rows (typically a sample of the full dataset). A row source is
        any object with a ``shape`` attribute and a ``rows(idx)`` method returning
        the float32 rows at positions ``idx``, in that order; it lets the sample
        stay on disk.
    n_clusters: int
        Number of centroids to fit.
    n_epochs: int (default 2)
        Number of shuffled passes over the rows.
    batch_size, peak_step: optional
        Default to the paper's fitted laws.
    revival: "mass" or "none"
        "mass" revives clusters whose moving-average share of rows falls below
        ``revival_share / n_clusters`` by splitting the cluster with the largest
        moving-average error, every ``revival_every`` batches. Note that mass-based
        revival can hurt on low intrinsic dimension data (arXiv 2611.22065).
    chunk_rows: int or None
        Each epoch reads its shuffled rows in chunks of about this many rows, so at
        most one chunk is in memory at a time. Defaults to the whole sample. Every
        batch is still a uniform draw from the sample.
    random_state: int, RandomState or None
        Controls the initial centroids and the order of the training rows.

    Returns
    -------
    centroids: array of shape (n_clusters, n_features), float32
    """
    if hasattr(X, "rows"):
        source = X
    else:
        source = _ArrayRows(np.ascontiguousarray(X, dtype=np.float32))
    n, d = source.shape
    k = _check_count("n_clusters", n_clusters)
    n_epochs = _check_count("n_epochs", n_epochs)
    if k < 1 or k > n:
        raise ValueError(f"n_clusters must be in [1, {n}], got {k}")
    rng = np.random.RandomState(random_state) if not isinstance(
        random_state, np.random.RandomState
    ) else random_state

    if batch_size is None:
        batch_size = emeans_batch_size(n, k, n_epochs)
    batch_size = min(_check_count("batch_size", batch_size), n)
    if peak_step is None:
        peak_step = emeans_peak_step(n, k, batch_size, n_epochs)
    n_batches = (n + batch_size - 1) // batch_size
    total = max(1, n_epochs * n_batches)
    if chunk_rows is None:
        chunk_batches = n_batches
    else:
        chunk_batches = max(1, _check_count("chunk_rows", chunk_rows) // batch_size)

    if init == "k-means++":
        seeds = _kmeanspp(source, k, rng)
    elif init == "random":
        seeds = source.rows(rng.choice(n, k, replace=False))
    else:
        raise ValueError("init must be 'random' or 'k-means++'")
    counts = np.full(k, 1e-10, dtype=np.float64)
    sums = seeds.astype(np.float64) * counts[:, None]
    errors = np.zeros(k, dtype=np.float64)

    last_sums = np.zeros((k, d), dtype=np.float64)
    last_counts = np.zeros(k, dtype=np.int64)

    t = 0
    for epoch in range(n_epochs):
        order = rng.permutation(n)
        is_last = epoch == n_epochs - 1
        for b in range(n_batches):
            if b % chunk_batches == 0:
                stop = min(b + chunk_batches, n_batches) * batch_size
                chunk = source.rows(order[b * batch_size : stop])
            lo = (b % chunk_batches) * batch_size
            batch = chunk[lo : lo + batch_size]
            centroids = (sums / counts[:, None]).astype(np.float32)
            vals = power_values(batch, centroids)
            labels = np.argmin(vals, axis=1)
            sq_err = vals[np.arange(labels.shape[0]), labels]

            n_j = np.bincount(labels, minlength=k).astype(np.float64)
            s_j = _cluster_sums(batch, labels, k)
            e_j = np.bincount(labels, weights=sq_err, minlength=k)

            a = peak_step * (
                min_step_fraction
                + (1.0 - min_step_fraction) * 0.5 * (1.0 + np.cos(np.pi * t / total))
            )
            counts = (1.0 - a) * counts + a * n_j
            sums = (1.0 - a) * sums + a * s_j
            # At a full step an unassigned centroid loses even its seed mass.
            # Retain its previous position until it gets a row or is revived.
            empty = counts == 0
            if empty.any():
                counts[empty] = 1e-10
                sums[empty] = centroids[empty].astype(np.float64) * 1e-10
            errors = (1.0 - a) * errors + a * e_j

            if is_last:
                last_counts += n_j.astype(np.int64)
                last_sums += s_j

            t += 1
            if (
                revival == "mass"
                and k > 1
                and t % revival_every == 0
                and not (is_last and finalize == "last_epoch" and n_epochs > 1)
            ):
                share = counts / counts.sum()
                dead = np.flatnonzero(share < revival_share / k)
                for j in dead:
                    donor = int(np.argmax(errors))
                    if donor == j or counts[donor] <= 0:
                        continue
                    members = np.flatnonzero(labels == donor)
                    if members.shape[0] == 0:
                        continue
                    x = batch[members[rng.randint(members.shape[0])]].astype(np.float64)
                    half = counts[donor] / 2.0
                    sums[donor] *= 0.5
                    counts[donor] = half
                    errors[donor] *= 0.5
                    counts[j] = half
                    sums[j] = x * half
                    errors[j] = errors[donor]
                    if is_last:
                        last_counts[j] = 0
                        last_sums[j] = 0.0
                if verbose and dead.shape[0] > 0:
                    print(f"e-means: revived {dead.shape[0]} clusters at step {t}")

    centroids = (sums / counts[:, None]).astype(np.float32)
    if finalize == "lloyd_step":
        last_sums[:] = 0.0
        last_counts[:] = 0
        step_rows = max(batch_size, min(65536, chunk_batches * batch_size))
        for a in range(0, n, step_rows):
            batch = source.rows(np.arange(a, min(a + step_rows, n)))
            labels = np.argmin(power_values(batch, centroids), axis=1)
            last_counts += np.bincount(labels, minlength=k)
            last_sums += _cluster_sums(batch, labels, k)
    elif finalize != "last_epoch":
        raise ValueError("finalize must be 'last_epoch' or 'lloyd_step'")
    have = last_counts > 0
    centroids[have] = (last_sums[have] / last_counts[have, None]).astype(np.float32)
    return centroids


class _ArrayRows:
    """Row source over an in-memory array (see ``emeans``)."""

    def __init__(self, X):
        self.X = X
        self.shape = X.shape

    def rows(self, idx):
        return self.X[idx]


def _kmeanspp(X, k, rng, max_rows=None):
    """Greedy-free k-means++ seeding on a subsample of at most ``max_rows`` rows
    (default ``64 * k``). X is an array or a row source."""
    if not hasattr(X, "rows"):
        X = _ArrayRows(np.ascontiguousarray(X, dtype=np.float32))
    n = X.shape[0]
    m = min(n, max_rows or 64 * k)
    sub = X.rows(rng.choice(n, m, replace=False) if m < n else np.arange(n))
    centers = np.empty((k, X.shape[1]), dtype=np.float32)
    centers[0] = sub[rng.randint(m)]
    d2 = power_values(sub, centers[:1])[:, 0].astype(np.float64)
    for i in range(1, k):
        total = d2.sum()
        if total <= 0:
            j = rng.randint(m)
        else:
            j = int(np.searchsorted(np.cumsum(d2), rng.uniform(0, total)))
            j = min(j, m - 1)
        centers[i] = sub[j]
        d2 = np.minimum(d2, power_values(sub, centers[i : i + 1])[:, 0])
    return centers


# ---------------------------------------------------------------------------
# capped spill balancing
# ---------------------------------------------------------------------------


def balance_offsets(
    X,
    centroids,
    spill,
    cap,
    n_iter=400,
    step=0.5,
    tol=0.0,
    verbose=False,
):
    """Tune offsets ``lam_j >= 0`` added to squared distances so that, on the sample
    X, no cluster appears in more than ``cap`` rows' top-``spill`` sets.

    ``cap`` is a fraction of the sample size. Update rule (annealed ``step``)::

        lam_j <- max(0, lam_j + step_t * g * clip(count_j / target - 1, -1, 1))

    where ``g`` is the median gap between each row's ``spill``-th and
    ``(spill+1)``-th power distances. Clusters below the cap are never pushed above
    zero, so only oversized clusters shed rows.

    Returns
    -------
    offsets: array of shape (n_clusters,), float32
    max_fraction: float, the largest cluster's share of sample rows at the end.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = X.shape[0]
    k = centroids.shape[0]
    spill = _check_count("spill", spill)
    if spill >= k:
        raise ValueError("spill must be smaller than the number of clusters")
    base = power_values(X, centroids)
    lam = np.zeros(k, dtype=np.float32)
    target = cap * n

    idx, vals, nxt = _row_top_s(base, spill)
    gaps = nxt - vals[:, -1]
    g = float(np.median(gaps[np.isfinite(gaps)])) if np.any(np.isfinite(gaps)) else 1.0
    if g <= 0:
        g = float(np.mean(gaps[np.isfinite(gaps)])) or 1.0

    counts = _bincount_2d(idx, k)
    workers = numba.get_num_threads()
    for it in range(n_iter):
        if counts.max() <= target * (1.0 + tol):
            break
        eta = step * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * it / n_iter)))
        ratio = np.clip(counts / target - 1.0, -1.0, 1.0)
        lam = np.maximum(lam + (eta * g * ratio).astype(np.float32), 0.0).astype(
            np.float32
        )
        counts = _top_s_counts(base, lam, spill, workers)
        if verbose and it % 50 == 0:
            print(f"balance_offsets: iter {it}, max share {counts.max() / n:.4f}")

    return lam, float(counts.max()) / n


# ---------------------------------------------------------------------------
# assignment and certification
# ---------------------------------------------------------------------------


def assign_top_s(
    X,
    centroids,
    spill,
    offsets=None,
    centroid_sqnorms=None,
    centroid_dists=None,
    trim_radius=None,
):
    """Assign rows to their ``spill`` smallest power distances.

    If ``trim_radius`` is given, assignments beyond the first are dropped (set to
    -1) when the row's margin to that cluster's bisector exceeds ``trim_radius``.

    Returns
    -------
    labels: array (n, spill) int32, sorted by power distance; -1 where trimmed.
    margins: array (n, spill) float32; 0 in column 0.
    """
    spill = _check_count("spill", spill)
    if spill > len(centroids):
        raise ValueError("spill cannot exceed the number of clusters")
    vals = power_values(X, centroids, centroid_sqnorms, offsets)
    labels, top_vals, _ = _row_top_s(vals, spill)
    if np.any(labels < 0):
        raise ValueError("Could not assign every row to finite power distances")
    if centroid_dists is None:
        centroid_dists = centroid_distance_matrix(centroids)
    elif centroid_dists.shape != (len(centroids), len(centroids)):
        raise ValueError("centroid_dists must be a square matrix of centroid distances")
    margins = _power_margins(top_vals, labels, centroid_dists)
    if trim_radius is not None and spill > 1:
        trim = margins > trim_radius
        trim[:, 0] = False
        labels[trim] = -1
    return labels, margins


def certify(
    X,
    labels,
    kth_dist,
    centroids,
    offsets=None,
    centroid_sqnorms=None,
    centroid_dists=None,
    max_report=4,
):
    """Find clusters that could contain a true neighbour a row has not been
    compared against.

    ``kth_dist`` is the row's current k-th neighbour distance (euclidean, not
    squared); it bounds the true k-NN radius from above. A cluster not in the row's
    assignment is *uncertified* when its power cell may come within ``kth_dist``.

    Returns
    -------
    n_uncertified: array (n,) int32
        Number of uncertified clusters per row.
    worst: array (n, max_report) int32
        Cluster IDs in increasing order of the bound relative to
        ``kth_dist``, padded with -1.
    """
    max_report = _check_count("max_report", max_report)
    labels = np.asarray(labels)
    kth_dist = np.ascontiguousarray(kth_dist, dtype=np.float32)
    if (labels.ndim != 2 or labels.shape[0] != len(X)
            or not np.issubdtype(labels.dtype, np.integer)
            or (labels.size and (labels.min() < -1 or labels.max() >= len(centroids)))):
        raise ValueError("labels must have one row per point and valid cluster indices or -1")
    if kth_dist.shape != (len(X),):
        raise ValueError("kth_dist must have one distance per point")
    vals = power_values(X, centroids, centroid_sqnorms, offsets)
    if centroid_dists is None:
        centroid_dists = centroid_distance_matrix(centroids)
    elif centroid_dists.shape != (len(centroids), len(centroids)):
        raise ValueError("centroid_dists must be a square matrix of centroid distances")
    return _certify_rows(
        vals,
        np.ascontiguousarray(labels, dtype=np.int32),
        centroid_dists,
        kth_dist,
        max_report,
    )
