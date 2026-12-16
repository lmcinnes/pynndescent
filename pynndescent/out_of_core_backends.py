"""Dask and Ray execution of :func:`pynndescent.out_of_core.build_knn_graph`.

When the input is a dask array, a Ray Dataset or a list of Ray object refs, the
build runs the same algorithm as the file-based path, but the large intermediate
data never touch ``work_dir``:

* The pre-flight, e-means and offset fitting run on the driver from row samples
  gathered from the input blocks. The e-means sample is spilled to a local
  temporary directory and read back in chunks of at most ``memory_budget_rows``
  rows, so the driver holds no more than that.
* The spilled assignment is a shuffle: one task per input block assigns its rows
  and returns one piece per cluster.
* One task per cluster gathers its pieces, builds the cluster graph and returns
  one piece per input block.
* One task per input block merges its pieces into the final rows.

The shuffled rows and cluster graphs live in the framework's memory, which
spills to disk under pressure: dask.distributed workers spill at their memory
thresholds, and Ray spills its object store. With dask's local schedulers (no
``distributed.Client``) nothing spills, so use a ``LocalCluster`` for data
larger than memory on one machine.

The result comes back in the same form as the input, with one output block per
input block: two dask arrays (already persisted), or two lists of Ray object
refs (``np.concatenate(ray.get(refs))`` assembles them).

There are ``n_blocks * n_clusters`` shuffle pieces and as many cluster-output
pieces, so keep input blocks large (tens of thousands of rows or more).

Every task's numba kernels already use all of a machine's cores, and tasks that
share a process take turns running them. Give dask workers one or two threads:
more threads only run more tasks' inputs and outputs in memory at once. A 7M-row,
256-dimensional build with one 12-thread worker and an 8 GB limit overran the
limit in the assignment pass, while the same worker with 2 threads peaked at
6.6 GB and spilled 18 GB to disk.

Ray tasks each run in their own worker process, so concurrency is set by CPU
reservations instead: every task reserves ``task_cpus`` CPUs (default: half a
node, so two at a time) and runs numba on that many threads, and cluster builds
reserve a whole node. With one CPU per task, a 12-CPU node ran twelve
assignment tasks at once (14 GB), and their imports and freed memory stayed in
Ray's idle worker processes afterwards.
"""

import os
import shutil
import tempfile
import threading
import time

import numpy as np

from pynndescent.coarse import (
    assign_top_s,
    balance_offsets,
    centroid_distance_matrix,
    emeans,
)
from pynndescent.out_of_core import (
    BlockStore,
    _SampleRows,
    _block_topk,
    _cluster_graph,
    _coassignment_ceiling,
    _finalize_rows,
    _group_by_label,
    _make_config,
    _normalize_rows,
    _push_rows,
    _topk_update,
)
from pynndescent.utils import deheap_sort, make_heap, ts

# Numba's default threading layers do not allow parallel kernels to be launched
# from two threads at once, and each kernel already uses every core, so tasks
# sharing a process (dask threads) take turns.
_NUMBA_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# task functions (module level so they pickle)
# ---------------------------------------------------------------------------


def _raw(block):
    """The 2D array of an input block. Ray Dataset blocks arrive as a dict of
    columns, which must hold exactly one column of vectors."""
    if isinstance(block, dict):
        if len(block) != 1:
            raise ValueError(
                "Ray Dataset inputs must have exactly one column holding the "
                f"vectors; got columns {sorted(block)}. Use ds.select_columns()."
            )
        block = next(iter(block.values()))
    if isinstance(block, np.ndarray) and block.dtype == object:
        block = np.stack(block)
    X = np.asarray(block)
    if X.ndim != 2:
        raise ValueError(f"Input blocks must be 2D, got shape {X.shape}")
    return X


def _rows(X, normalize):
    """Rows as C-contiguous float32, copied only when they must change. Blocks
    from Ray's object store are read-only views and stay zero-copy."""
    if normalize:
        X = np.array(X, dtype=np.float32, order="C", copy=True)
        return _normalize_rows(X)
    return np.ascontiguousarray(X, dtype=np.float32)


def _t_threaded(threads, fn, *args):
    """Run ``fn`` with numba limited to the CPUs the task reserved, so tasks in
    separate processes (Ray) do not oversubscribe the cores."""
    import numba

    numba.set_num_threads(max(1, min(int(threads), numba.config.NUMBA_NUM_THREADS)))
    return fn(*args)


def _ret(out):
    return out[0] if len(out) == 1 else tuple(out)


def _t_shape(block):
    return _raw(block).shape


def _t_take(block, local_ids, normalize):
    return _rows(_raw(block)[local_ids], normalize)


def _t_topk(block, start, Q, query_ids, k, normalize):
    X = _rows(_raw(block), normalize)
    with _NUMBA_LOCK:
        return _block_topk(Q, query_ids, X, start, k)


def _t_assign(block, start, part, normalize):
    """Assign one block; returns ``(counts, piece_0, ..., piece_{C-1})`` where a
    piece is ``(global ids, rows)`` in increasing id order."""
    X = _rows(_raw(block), normalize)
    C = part["centroids"].shape[0]
    with _NUMBA_LOCK:
        labels, _ = assign_top_s(
            X, part["centroids"], part["spill"], part["offsets"], part["c_sq"],
            part["c_dists"], part["trim"],
        )
    rows, keys, starts = _group_by_label(labels)
    gids = np.arange(start, start + X.shape[0], dtype=np.int64)
    empty = (np.zeros(0, dtype=np.int64), np.zeros((0, X.shape[1]), dtype=np.float32))
    pieces = [empty] * C
    counts = np.zeros(C, dtype=np.int64)
    for t, j in enumerate(keys):
        sel = rows[starts[t] : starts[t + 1]]
        pieces[int(j)] = (gids[sel], X[sel])
        counts[int(j)] = sel.shape[0]
    return (counts, *pieces)


def _t_cluster(j, block_starts, n_features, params, *pieces):
    """Build cluster ``j`` from its pieces; returns one ``(ids, idx, dist)`` piece
    per input block."""
    ids = np.concatenate([p[0] for p in pieces]) if pieces else np.zeros(0, np.int64)
    n_blocks = block_starts.shape[0] - 1
    if ids.shape[0] == 0:
        k = params["n_neighbors"]
        empty = (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, k), dtype=np.int32),
            np.zeros((0, k), dtype=np.float32),
        )
        return _ret([empty] * n_blocks)
    vecs = np.concatenate([p[1] for p in pieces]).reshape(-1, n_features)
    t0 = time.time()
    with _NUMBA_LOCK:
        gidx, dist = _cluster_graph(
            ids, vecs, j, params["n_neighbors"], params["build_width"],
            params["seed"], params["n_jobs"], params["brute_force_threshold"],
            params["nndescent_kwds"], params["metric"],
        )
    if params["verbose"]:
        print(ts(), f"cluster {j}: {ids.shape[0]} rows built in {time.time() - t0:.1f}s")
    bounds = np.searchsorted(ids, block_starts)
    return _ret(
        [
            (ids[bounds[i] : bounds[i + 1]], gidx[bounds[i] : bounds[i + 1]],
             dist[bounds[i] : bounds[i + 1]])
            for i in range(n_blocks)
        ]
    )


def _t_merge(start, n_rows, k, metric, include_self, *pieces):
    """Merge one input block's pieces from every cluster into its final rows."""
    h_idx, h_dist, _ = make_heap(n_rows, k)
    with _NUMBA_LOCK:
        for ids, idx, dist in pieces:
            if ids.shape[0] == 0:
                continue
            _push_rows(
                h_dist, h_idx, (ids - start).astype(np.int64),
                np.ascontiguousarray(idx, dtype=np.int32),
                np.ascontiguousarray(dist, dtype=np.float32),
            )
        deheap_sort(h_idx, h_dist)
    return _finalize_rows(h_idx, h_dist, start, metric, include_self)


# ---------------------------------------------------------------------------
# framework adapters
# ---------------------------------------------------------------------------


class _DaskOps:
    name = "dask"

    def __init__(self, x, cluster_task_cpus=None, task_cpus=None):
        import dask

        self.dask = dask
        if len(x.shape) != 2:
            raise ValueError("dask array input must be 2D")
        if x.numblocks[1] > 1:
            x = x.rechunk({1: -1})
        if any(np.isnan(c) for c in x.chunks[0]):
            x = x.compute_chunk_sizes()
        self.blocks = list(x.to_delayed().ravel())
        self.sizes = [int(c) for c in x.chunks[0]]
        self.n_features = int(x.shape[1])
        self.cluster_task_cpus = cluster_task_cpus

    def put(self, obj):
        return self.dask.delayed(obj, traverse=False)

    def submit(self, fn, *args, nout=1, priority=0, kind=None):
        with self.dask.annotate(priority=priority):
            if nout == 1:
                return [self.dask.delayed(fn, pure=True)(*args)]
            return list(self.dask.delayed(fn, nout=nout, pure=True)(*args))

    def get(self, handles):
        return list(self.dask.compute(*handles))

    def persist(self, handles):
        if not handles:
            return []
        return list(self.dask.persist(*handles))

    def wait(self, handles):
        try:
            from distributed import wait

            wait(handles)
        except (ImportError, ValueError):
            pass

    def output(self, merged, k):
        import dask.array as da

        idx = da.concatenate(
            [da.from_delayed(m[0], shape=(n, k), dtype=np.int32)
             for m, n in zip(merged, self.sizes)]
        )
        dist = da.concatenate(
            [da.from_delayed(m[1], shape=(n, k), dtype=np.float32)
             for m, n in zip(merged, self.sizes)]
        )
        return idx, dist

    def cluster_threads(self, n_jobs):
        return self.cluster_task_cpus or n_jobs


class _RayOps:
    name = "ray"

    def __init__(self, data, cluster_task_cpus=None, task_cpus=None):
        import ray

        self.ray = ray
        if not ray.is_initialized():
            ray.init()
        if isinstance(data, (list, tuple)):
            self.blocks = list(data)
        else:
            self.blocks = list(data.to_numpy_refs())
        self._remote = {}
        cpus = [
            n["Resources"].get("CPU", 0)
            for n in ray.nodes()
            if n.get("Alive") and n["Resources"].get("CPU", 0) > 0
        ]
        node_cpus = int(min(cpus)) if cpus else 1
        self.cluster_task_cpus = int(cluster_task_cpus or node_cpus)
        self.task_cpus = int(task_cpus or max(1, node_cpus // 2))
        shapes = self.get(
            [h for b in self.blocks for h in self.submit(_t_shape, b)]
        )
        widths = {s[1] for s in shapes}
        if len(widths) != 1:
            raise ValueError("All input blocks must have the same number of columns")
        self.sizes = [int(s[0]) for s in shapes]
        self.n_features = int(widths.pop())

    def _fn(self, fn):
        if fn not in self._remote:
            self._remote[fn] = self.ray.remote(fn)
        return self._remote[fn]

    def put(self, obj):
        return self.ray.put(obj)

    def submit(self, fn, *args, nout=1, priority=0, kind=None):
        # Every task reserves several CPUs. That bounds how many run per node, and
        # so the memory held at once; it matches numba's threads to the
        # reservation; and it keeps the number of worker processes that ever
        # import pynndescent small. Ray keeps idle workers alive (up to one per
        # CPU) and each holds what it last used, so tasks spread over every worker
        # cost several hundred MB per CPU even when few run at once.
        if kind == "cluster":
            cpus = self.cluster_task_cpus
        else:
            cpus = self.task_cpus
        out = (
            self._fn(_t_threaded)
            .options(num_returns=nout, num_cpus=cpus)
            .remote(cpus, fn, *args)
        )
        return [out] if nout == 1 else list(out)

    def get(self, handles):
        return self.ray.get(list(handles))

    def persist(self, handles):
        return list(handles)

    def wait(self, handles):
        if handles:
            self.ray.wait(list(handles), num_returns=len(handles), fetch_local=False)

    def output(self, merged, k):
        return [m[0] for m in merged], [m[1] for m in merged]

    def cluster_threads(self, n_jobs):
        return self.cluster_task_cpus


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def build(
    framework,
    data,
    *,
    kind,
    n_neighbors,
    memory_budget_rows,
    n_clusters,
    spill,
    cap_headroom,
    n_jobs,
    random_state,
    sample_size,
    emeans_epochs,
    revival,
    preflight_queries,
    spill_tau,
    include_self,
    brute_force_threshold,
    build_width,
    nndescent_kwds,
    return_report,
    verbose,
    cluster_task_cpus=None,
    task_cpus=None,
    sample_dir=None,
):
    """Run :func:`~pynndescent.out_of_core.build_knn_graph` on a dask array or Ray
    data. Called by ``build_knn_graph``; its ``framework_kwds`` are:

    cluster_task_cpus: int, optional
        Threads (and, for Ray, CPUs reserved) per cluster build. Ray defaults to
        the CPU count of the smallest node, so each node builds one cluster at a
        time with all of its cores; dask defaults to ``n_jobs``.
    task_cpus: int, optional
        Ray only: CPUs reserved (and numba threads used) by each assignment,
        pre-flight and merge task. Defaults to half the smallest node's CPUs, so
        at most two run per node. Each holds several times its block's size in
        memory at its peak, so lower concurrency (a larger value) for large blocks.
    sample_dir: str, optional
        Local directory for the driver's e-means sample (default: a temporary
        directory, removed afterwards).
    """
    ops = (_DaskOps if framework == "dask" else _RayOps)(
        data, cluster_task_cpus=cluster_task_cpus, task_cpus=task_cpus
    )
    normalize = kind == "cosine"
    sizes = np.asarray(ops.sizes, dtype=np.int64)
    block_starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    N, d = int(block_starts[-1]), ops.n_features
    config, cap_fraction = _make_config(
        N, d, kind, n_neighbors, memory_budget_rows, n_clusters, spill,
        cap_headroom, random_state, sample_size, emeans_epochs, revival,
        spill_tau, preflight_queries, brute_force_threshold, build_width,
    )
    k, C, s = config["n_neighbors"], config["n_clusters"], config["spill"]
    rng = np.random.RandomState(config["random_state"])
    sample_ids = np.sort(rng.choice(N, config["sample_size"], replace=False))
    query_ids = np.sort(rng.choice(N, config["preflight_queries"], replace=False))
    report = {"timings": {}, "framework": ops.name, "n_blocks": len(ops.sizes)}

    def log(*args):
        if verbose:
            print(ts(), *args)

    def take_handles(ids):
        """Per-block handles to the rows at sorted global ``ids``."""
        blk = np.searchsorted(block_starts, ids, side="right") - 1
        out = []
        for b in np.unique(blk):
            local = ids[blk == b] - block_starts[b]
            out += ops.submit(_t_take, ops.blocks[b], local, normalize)
        return out

    def take(ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.shape[0] == 0:
            return np.zeros((0, d), dtype=np.float32)
        return np.concatenate(ops.get(take_handles(ids)))

    # ---- phase 0: pre-flight ----------------------------------------------
    pf_idx = None
    radius = None
    if config["preflight_queries"] > 0:
        t0 = time.time()
        log("phase 0: exact k-NN of", query_ids.shape[0], "query rows")
        Q = take(query_ids)
        Qh, qh = ops.put(Q), ops.put(query_ids)
        handles = []
        for b, blk in enumerate(ops.blocks):
            handles += ops.submit(
                _t_topk, blk, int(block_starts[b]), Qh, qh, k, normalize
            )
        best_i = np.full((Q.shape[0], k), -1, dtype=np.int64)
        best_v = np.full((Q.shape[0], k), np.inf, dtype=np.float32)
        for ti, tv in ops.get(handles):
            best_i, best_v = _topk_update(best_i, best_v, ti, tv, k)
        pf_idx = best_i
        radius = float(np.quantile(np.sqrt(best_v[:, -1]), 0.9))
        report["preflight_knn_radius_p90"] = radius
        report["timings"]["phase0"] = time.time() - t0
    if config["spill_tau"] is not None and radius is None:
        raise ValueError("spill_tau needs the pre-flight (preflight_queries > 0)")

    # ---- phase 1: e-means on a sample spilled to local disk ----------------
    t0 = time.time()
    log("phase 1: e-means,", C, "clusters on", sample_ids.shape[0], "rows")
    tmp = tempfile.mkdtemp(prefix="pynnd_sample_", dir=sample_dir)
    try:
        paths = []
        batch = max(1, config["cap_rows"])
        for a in range(0, sample_ids.shape[0], batch):
            part = take(sample_ids[a : a + batch])
            paths.append(os.path.join(tmp, f"s{len(paths):05d}.npy"))
            np.save(paths[-1], part)
            del part
        sample_store = BlockStore(paths)
        centroids = emeans(
            _SampleRows(sample_store, np.arange(sample_ids.shape[0])),
            C,
            chunk_rows=config["cap_rows"],
            n_epochs=config["emeans_epochs"],
            revival=config["revival"],
            random_state=config["random_state"],
            verbose=verbose,
        )
        report["timings"]["phase1"] = time.time() - t0

        # ---- phase 2a: offsets ---------------------------------------------
        t0 = time.time()
        bal_ids = sample_ids
        if bal_ids.shape[0] > 200_000:
            bal_ids = np.sort(rng.choice(sample_ids, 200_000, replace=False))
        bal = sample_store.take(np.searchsorted(sample_ids, bal_ids))
        offsets, max_share = balance_offsets(bal, centroids, s, cap_fraction)
        del bal, sample_store
        report["offset_sample_max_share"] = max_share
        report["timings"]["phase2a"] = time.time() - t0
        log(f"phase 2a: offsets fitted, sample max share {max_share:.4f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    c_sq = np.einsum("ij,ij->i", centroids, centroids)
    c_dists = centroid_distance_matrix(centroids)
    trim = None if config["spill_tau"] is None else config["spill_tau"] * radius
    if pf_idx is not None:
        ceiling = _coassignment_ceiling(
            take, query_ids, pf_idx, centroids, s, offsets, c_sq, c_dists, trim
        )
        report["coassignment_ceiling"] = ceiling
        log(f"co-assignment ceiling {ceiling:.4f}")

    # ---- phase 2b: shuffle -------------------------------------------------
    t0 = time.time()
    log("phase 2b: assigning rows to", s, "of", C, "clusters")
    part = ops.put(
        dict(centroids=centroids, offsets=offsets, c_sq=c_sq, c_dists=c_dists,
             spill=s, trim=trim)
    )
    assigned = []
    for b, blk in enumerate(ops.blocks):
        assigned.append(
            ops.persist(
                ops.submit(_t_assign, blk, int(block_starts[b]), part, normalize,
                           nout=C + 1)
            )
        )
    counts = np.sum(ops.get([a[0] for a in assigned]), axis=0)
    report["cluster_size_max"] = int(counts.max())
    report["cluster_size_mean"] = float(counts.mean())
    report["replication_factor"] = float(counts.sum() / N)
    report["timings"]["phase2b"] = time.time() - t0
    if counts.max() > config["cap_rows"]:
        import warnings

        warnings.warn(
            f"The largest cluster has {int(counts.max())} rows, over the budget of "
            f"{config['cap_rows']}; it will be built anyway."
        )

    # ---- phases 3-4: cluster builds and merge -------------------------------
    t0 = time.time()
    log("phase 3-4: building", C, "cluster graphs and merging")
    params = ops.put(
        dict(
            n_neighbors=k,
            build_width=config["build_width"],
            metric=config["metric"],
            seed=config["random_state"],
            n_jobs=ops.cluster_threads(n_jobs),
            brute_force_threshold=config["brute_force_threshold"],
            nndescent_kwds=nndescent_kwds,
            verbose=verbose,
        )
    )
    starts_h = ops.put(block_starts)
    n_blocks = len(ops.blocks)
    clusters = [None] * C
    # Largest clusters first, so the slowest builds do not start last.
    for rank, j in enumerate(np.argsort(-counts, kind="stable")):
        j = int(j)
        clusters[j] = ops.submit(
            _t_cluster, j, starts_h, d, params, *[a[1 + j] for a in assigned],
            nout=n_blocks, priority=C - rank, kind="cluster",
        )
    del assigned
    merged = []
    for b in range(n_blocks):
        merged.append(
            ops.submit(
                _t_merge, int(block_starts[b]), int(sizes[b]), k, config["metric"],
                bool(include_self), *[clusters[j][b] for j in range(C)], nout=2,
            )
        )
    del clusters
    # One persist call for everything: with dask, persisting blocks separately
    # would recompute the shared cluster builds for each block.
    flat = ops.persist([h for m in merged for h in m])
    merged = [flat[2 * b : 2 * b + 2] for b in range(n_blocks)]
    ops.wait(flat)
    report["timings"]["phase3_4"] = time.time() - t0
    indices, distances = ops.output(merged, k)
    if framework == "dask":
        indices, distances = ops.dask.persist(indices, distances)
    if return_report:
        return indices, distances, report
    return indices, distances
