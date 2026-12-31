"""Overlapping two-level spherical partitions for normalized dense data.

All points vote for four coarse groups and up to two leaders within each
group. Local leaders only have to compete within their own coarse group.
Training uses subsamples. Final assignment always uses every point and feature.
"""
import numba as nb
import numpy as np
from threadpoolctl import threadpool_limits


MIN_LEADER_ROWS = 1_000_000
MIN_SHARD_ROWS = 100_000
LEAF_CAP = 192
LEAF_TARGET = 110


def resolve_tree_init(
    mode,
    data,
    metric,
    n_trees,
    leaf_size,
    max_depth,
    tree_codes,
    init_graph,
    sparse,
    *,
    shard_width=None,
):
    """Respect explicit tree configuration and supplied initial graphs."""
    if mode not in (True, False, "auto", "leaders"):
        raise ValueError("tree_init must be True, False, 'auto' or 'leaders'")
    if not mode or n_trees == 0 or init_graph is not None:
        return False
    supported = not sparse and metric in ("cosine", "dot")
    if mode == "leaders":
        if not supported:
            raise ValueError("tree_init='leaders' requires dense cosine or dot data")
        return "leaders"
    # Shard builds with narrow queues benefit at smaller sizes than the
    # full input. They also have more overlap from the outer partition.
    threshold = (
        MIN_SHARD_ROWS
        if shard_width is not None and shard_width <= 32
        else MIN_LEADER_ROWS
    )
    if (
        mode == "auto"
        and supported
        and data.shape[0] >= threshold
        and n_trees is None
        and leaf_size is None
        and max_depth == 200
        and tree_codes == "auto"
    ):
        return "leaders"
    return True


@nb.njit(cache=True)
def _group(ids, assign, size):
    counts = np.zeros(size + 1, np.int64)
    for i in range(len(ids)):
        for g in assign[i]:
            if g >= 0:
                counts[g + 1] += 1
    starts = np.cumsum(counts)
    cursor = starts.copy()
    members = np.empty(starts[-1], np.int32)
    for i in range(len(ids)):
        for g in assign[i]:
            if g >= 0:
                members[cursor[g]] = ids[i]
                cursor[g] += 1
    return members, starts


@nb.njit(cache=True)
def _blocks(members, starts, cap):
    # Keep skewed buckets from turning into quadratic joins.
    total = 0
    for g in range(len(starts) - 1):
        total += (starts[g + 1] - starts[g] + cap - 1) // cap
    leaves = np.full((total, cap), -1, np.int32)
    dst = 0
    for g in range(len(starts) - 1):
        a, b = starts[g], starts[g + 1]
        size = b - a
        chunks = (size + cap - 1) // cap
        for i in range(chunks):
            lo, hi = a + size * i // chunks, a + size * (i + 1) // chunks
            leaves[dst, : hi - lo] = members[lo:hi]
            dst += 1
    return leaves


@nb.njit(cache=True, parallel=True)
def _best4(scores, out):
    """Stable descending indices only. The coarse level has at least four centers."""
    for i in nb.prange(len(scores)):
        a = b = c = d = np.float32(-np.inf)
        ia = ib = ic = id_ = -1
        for j in range(scores.shape[1]):
            v = scores[i, j]
            if v > d:
                d, id_ = v, j
                if v > c:
                    d, id_ = c, ic
                    c, ic = v, j
                    if v > b:
                        c, ic = b, ib
                        b, ib = v, j
                        if v > a:
                            b, ib = a, ia
                            a, ia = v, j
        out[i, 0] = ia
        out[i, 1] = ib
        if out.shape[1] > 2:
            out[i, 2] = ic
        if out.shape[1] > 3:
            out[i, 3] = id_


@nb.njit(cache=True)
def _best2(scores, out, offset):
    for i in range(len(scores)):
        a = b = np.float32(-np.inf)
        ia = ib = -1
        for j in range(scores.shape[1]):
            v = scores[i, j]
            if v > b:
                b, ib = v, offset + j
                if v > a:
                    b, ib = a, ia
                    a, ia = v, offset + j
        out[i, 0], out[i, 1] = ia, ib


@nb.njit(parallel=True, cache=True, fastmath=True)
def _centroids(x, ids, starts, fallback):
    result = np.empty_like(fallback)
    for g in nb.prange(len(starts) - 1):
        a, b = starts[g], starts[g + 1]
        result[g].fill(0)
        for j in range(a, b):
            for d in range(x.shape[1]):
                result[g, d] += x[ids[j], d]
        mag = np.float32(0)
        for d in range(x.shape[1]):
            mag += result[g, d] * result[g, d]
        if mag > 0:
            scale = np.float32(1) / np.sqrt(mag)
            for d in range(x.shape[1]):
                result[g, d] *= scale
        else:
            result[g, :] = fallback[g, :]
    return result


@nb.njit(cache=True, fastmath=True)
def _update_local(z, centers, tile):
    """Use only the winner in the fitting pass. A center may have no votes."""
    cent = np.zeros_like(centers)
    for base in range(0, len(z), tile):
        a, b = base, min(len(z), base + tile)
        sampled = z[a:b]
        scores = sampled @ centers.T
        for i in range(len(sampled)):
            g = np.argmax(scores[i])
            for d in range(z.shape[1]):
                cent[g, d] += sampled[i, d]
    for g in range(len(cent)):
        mag = np.float32(0)
        for d in range(z.shape[1]):
            mag += cent[g, d] * cent[g, d]
        if mag > 0:
            scale = np.float32(1) / np.sqrt(mag)
            for d in range(z.shape[1]):
                cent[g, d] *= scale
        else:
            cent[g, :] = centers[g, :]
    return cent


def _train(x, initial, seed):
    """One spherical Lloyd update on a sample of ~64 rows per center."""
    count = len(initial)
    n = min(64 * count, len(x))
    ids = (
        np.random.default_rng(seed + 137)
        .choice(len(x), n, replace=False)
        .astype(np.int32)
    )
    near = np.empty((n, 2), np.int32)
    tile = min(8192, max(1, (1 << 24) // count))
    for a in range(0, n, tile):
        b = min(n, a + tile)
        _best4(x[ids[a:b]] @ initial.T, near[a:b])
    points, offsets = _group(ids, near[:, :1], count)
    return _centroids(x, points, offsets, initial)


@nb.njit(cache=True)
def _sample_order(n, budget, seed):
    """Stable split from a partial Fisher-Yates draw with an independent stream per group."""
    perm = np.arange(n, dtype=np.int32)
    selected = np.zeros(n, np.uint8)
    x = np.uint64(seed) + np.uint64(1)
    for j in range(budget):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        k = j + np.int64(z % np.uint64(n - j))
        selected[perm[k]] = 1
        perm[k] = perm[j]
    a, b = 0, budget
    for j in range(n):
        if selected[j]:
            perm[a] = j
            a += 1
        else:
            perm[b] = j
            b += 1
    return perm


@nb.njit(parallel=True, cache=True)
def _fit_groups(x, members, starts, prefix, reps, order, seed, nt):
    """Distribute the largest groups round-robin. Bound the temporary scores."""
    out = np.empty((len(members), 2), np.int32)
    for t in nb.prange(nt):
        for q in range(t, len(order), nt):
            g = order[q]
            a, b = starts[g], starts[g + 1]
            lo, hi = prefix[g], prefix[g + 1]
            if lo == hi:
                continue
            # Pack once, putting the random training half first. Restore row
            # order before splitting large buckets so ties stay reproducible.
            budget = int(np.rint((b - a) * 0.5))
            perm = _sample_order(b - a, budget, seed * 1000003 + g)
            z = x[members[a:b][perm]]
            centers = x[reps[lo:hi]]
            tile = min(512, max(1, (1 << 20) // (hi - lo)))
            if budget:
                centers = _update_local(z[:budget], centers, tile)
            votes = np.empty((b - a, 2), np.int32)
            for i in range(0, b - a, tile):
                j = min(b - a, i + tile)
                _best2(z[i:j] @ centers.T, votes[i:j], lo)
            for i in range(b - a):
                out[a + perm[i], 0] = votes[i, 0]
                out[a + perm[i], 1] = votes[i, 1]
    return out


def make_leader_leaves(x, seed):
    """Return int32 leaves, padded with -1 and capped individually, in leader order."""
    n = len(x)
    if n <= LEAF_CAP:
        return np.arange(n, dtype=np.int32).reshape(1, n)
    rng = np.random.default_rng(seed)
    count = min(n, max(32, round(0.6 * np.sqrt(n))))
    centers = _train(x, x[rng.choice(n, count, replace=False)], seed)
    coarse = np.empty((n, 4), np.int32)
    # Bound the score matrix even for very large inputs.
    tile = min(16384, max(1, (1 << 24) // count))
    for a in range(0, n, tile):
        b = min(n, a + tile)
        _best4(x[a:b] @ centers.T, coarse[a:b])
    members, starts = _group(np.arange(n, dtype=np.int32), coarse, count)
    del coarse, centers
    sizes = np.diff(starts)
    # Each member casts two votes. Small groups may have just one leader.
    counts = np.minimum(
        sizes, np.maximum(2, np.rint(2 * sizes / LEAF_TARGET).astype(np.int64))
    )
    prefix = np.r_[0, np.cumsum(counts)]
    reps = np.empty(prefix[-1], np.int32)
    for g in range(count):
        reps[prefix[g] : prefix[g + 1]] = rng.choice(
            members[starts[g] : starts[g + 1]], counts[g], replace=False
        )
    # One independent matrix product per worker. Avoid a BLAS pool per product.
    with threadpool_limits(limits=1, user_api="blas"):
        local = _fit_groups(
            x,
            members,
            starts,
            prefix,
            reps,
            np.argsort(-sizes),
            seed,
            nb.get_num_threads(),
        )
    ids, offsets = _group(members, local, len(reps))
    return _blocks(ids, offsets, LEAF_CAP)
