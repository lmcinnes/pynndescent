"""Batch k-NN queries against an out-of-core build's partition.

:func:`query_partitions` answers a batch of queries from the ``work_dir`` of a
:func:`~pynndescent.out_of_core.build_knn_graph` run without holding the data in
memory:

1. *Route*: each query goes to its ``n_probes`` nearest clusters by power
   distance (squared distance to the centroid plus the cluster's offset), the
   same rule that assigned rows to clusters, so the clusters holding a query's
   neighbours are the ones a row at the query's position would have joined.
2. *Search*: one cluster at a time, a search index is prepared from the
   cluster's shard and its k-NN graph from the build (no further NNDescent
   iterations), and every query routed to it is answered.
3. *Merge*: each query's per-cluster results are merged by global id. A row can
   sit in several probed clusters, so duplicates are removed.

Distances are exact (computed on the stored float32 rows), so no rerank is
needed. Peak memory is one cluster's index plus the query batch.

Preparing a cluster's search index (search graph, trees, row order) costs far
more than searching it. :func:`prepare_partitions` does it once and saves each
index in ``work_dir/search``, without its rows. The rows are written once, in
the index's order, and memory-mapped when the index is loaded, so later query
batches only read what they touch.
"""

import json
import os
import pickle
import time

import numpy as np

from pynndescent.coarse import power_values, _row_top_s
from pynndescent.out_of_core import (
    _WorkDir,
    _load_shard,
    _normalize_rows,
    _push_rows,
)
from pynndescent.utils import deheap_sort, make_heap, ts


def route(queries, centroids, offsets, n_probes):
    """The ``n_probes`` nearest clusters of each query, by power distance."""
    vals = power_values(queries, centroids, offsets=offsets)
    labels, _, _ = _row_top_s(vals, int(min(n_probes, centroids.shape[0])))
    return labels


def _cluster_index(vecs, ids, graph_idx, graph_dist, seed, n_jobs, index_kwds):
    """An NNDescent search index over one cluster, initialised with its graph."""
    from pynndescent import NNDescent

    lidx = np.searchsorted(ids, np.maximum(graph_idx, 0)).astype(np.int32)
    lidx[graph_idx < 0] = -1
    kwds = dict(index_kwds or {})
    kwds.pop("n_iters", None)
    index = NNDescent(
        vecs,
        metric="euclidean",
        n_neighbors=graph_idx.shape[1],
        init_graph=lidx,
        init_dist=np.asarray(graph_dist, dtype=np.float32),
        n_iters=0,
        random_state=seed,
        n_jobs=n_jobs,
        **kwds,
    )
    # An index given init_graph skips tree initialisation, and prepare() then
    # builds no search tree: queries start from random vertices, the rows are
    # not reordered, and each index compiles its own search function. Asking
    # for trees here makes prepare() build the hub search tree from the graph,
    # as for an ordinary build, which also enables the shared cached search.
    index.tree_init = True
    index._rp_forest = ()
    return index


def _search_paths(wd, j):
    return (
        wd.sub("search", f"c{j:05d}.vecs.npy"),
        wd.sub("search", f"c{j:05d}.index.pkl"),
    )


def prepare_partitions(
    work_dir,
    n_jobs=-1,
    index_kwds=None,
    drop_shard_vectors=False,
    verbose=False,
):
    """Prepare and save every cluster's search index, for fast later queries.

    Each index is saved in ``work_dir/search`` as its pickled state without the
    rows, plus the rows in the index's own order as a ``.npy`` file, which is
    memory-mapped on load. Resumable: clusters already saved are skipped.

    Parameters
    ----------
    work_dir: str
        Work directory of a completed :func:`build_knn_graph` run.
    index_kwds: dict, optional
        Extra keyword arguments for the per-cluster :class:`NNDescent` indexes.
    drop_shard_vectors: bool (default False)
        Delete each cluster's build shard rows once its search copy is written.
        Halves the disk used, but the build can then no longer run its
        refinement phase or rebuild clusters.
    """
    wd = _WorkDir(work_dir)
    if not wd.is_done("phase3"):
        raise ValueError(f"{work_dir} holds no completed build (phase 3)")
    config = wd.read_json("config.json")
    os.makedirs(wd.sub("search"), exist_ok=True)
    spec = {"index_kwds": index_kwds or {}}
    spec_path = wd.sub("search", "spec.json")
    if os.path.exists(spec_path):
        with open(spec_path) as f:
            if json.load(f) != spec:
                raise ValueError(
                    f"{work_dir}/search was prepared with other index_kwds; remove it "
                    "to prepare again"
                )
    with open(spec_path, "w") as f:
        json.dump(spec, f)
    sizes = np.load(wd.sub("cluster_sizes.npy"))
    d = config["n_features"]
    t0 = time.time()
    for j in range(sizes.shape[0]):
        name = f"search/c{j:05d}"
        if sizes[j] == 0 or wd.is_done(name):
            continue
        ids, vecs = _load_shard(wd, j, d)
        g_idx = np.load(wd.graph(j, "idx"))
        vecs_path, state_path = _search_paths(wd, j)
        if ids.shape[0] <= g_idx.shape[1] + 1:
            # Too small for an index: queries scan it.
            np.save(vecs_path, vecs)
            state = None
        else:
            index = _cluster_index(
                vecs, ids, g_idx, np.load(wd.graph(j, "dist")),
                config["random_state"] + j, n_jobs, index_kwds,
            )
            index.prepare()
            np.save(vecs_path, np.asarray(index._raw_data))
            state = index.__getstate__()
            state["_raw_data"] = None
            del index
        with open(state_path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        if drop_shard_vectors:
            os.remove(wd.shard_vecs(j))
        wd.mark_done(name)
        if verbose:
            print(ts(), f"search index {j}: {ids.shape[0]} rows")
    wd.mark_done("search")
    if verbose:
        print(ts(), f"prepared {sizes.shape[0]} search indexes in {time.time() - t0:.1f}s")


def _load_cluster_index(wd, j, read_rows=False):
    """``(ids, index_or_None, rows)`` for a prepared cluster. ``rows`` are read
    into memory with one sequential read if ``read_rows``, else memory-mapped
    (copy-on-write, so the search sees a writable array)."""
    from pynndescent import NNDescent

    vecs_path, state_path = _search_paths(wd, j)
    ids = np.fromfile(wd.shard_ids(j), dtype=np.int64)
    rows = np.load(vecs_path) if read_rows else np.load(vecs_path, mmap_mode="c")
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    if state is None:
        return ids, None, rows
    state["_raw_data"] = rows
    index = NNDescent.__new__(NNDescent)
    index.__setstate__(state)
    return ids, index, rows


def query_partitions(
    work_dir,
    queries,
    k=10,
    n_probes=4,
    epsilon=0.1,
    route_with_offsets=True,
    n_jobs=-1,
    index_kwds=None,
    return_probe_results=False,
    read_rows_from=8,
    verbose=False,
):
    """Approximate k nearest neighbours of ``queries`` among the rows of a build.

    Parameters
    ----------
    work_dir: str
        Work directory of a completed :func:`build_knn_graph` run (phase 3 done).
    queries: array of shape (n_queries, n_features)
    k: int (default 10)
        Neighbours per query, at most the build's ``n_neighbors``.
    n_probes: int (default 4)
        Clusters searched per query.
    epsilon: float (default 0.1)
        Search breadth inside each cluster, as for :meth:`NNDescent.query`.
    route_with_offsets: bool (default True)
        Route by power distance, as rows were assigned. False routes by plain
        distance to the centroids.
    index_kwds: dict, optional
        Extra keyword arguments for the per-cluster :class:`NNDescent` indexes,
        when they are prepared on the fly (no :func:`prepare_partitions`).
    read_rows_from: int (default 8)
        With saved indexes, a cluster that at least this many queries are routed
        to is read into memory in one sequential read; below that its rows are
        memory-mapped and only the pages a search touches are read. A batch's
        searches touch most of a cluster's rows, and reading them as scattered
        pages is many times slower than one read.
    return_probe_results: bool (default False)
        Also return each probe's results, ``(idx, dist)`` of shape
        ``(n_queries, n_probes, k)`` ordered by probe rank, so the results for
        any smaller number of probes can be merged without searching again.

    Returns
    -------
    indices: array (n_queries, k) int64 (global row ids, -1 if fewer found)
    distances: array (n_queries, k) float32, in the build's metric
    probe_results: tuple, if ``return_probe_results``
    """
    wd = _WorkDir(work_dir)
    if not wd.is_done("phase3"):
        raise ValueError(f"{work_dir} holds no completed build (phase 3)")
    config = wd.read_json("config.json")
    if k > config["n_neighbors"]:
        raise ValueError(f"k must be at most the build's n_neighbors ({config['n_neighbors']})")
    metric = config["metric"]
    d = config["n_features"]
    Q = np.array(queries, dtype=np.float32, order="C", copy=True)
    if Q.ndim != 2 or Q.shape[1] != d:
        raise ValueError(f"queries must have shape (n, {d})")
    if metric == "cosine":
        _normalize_rows(Q)
    centroids = np.load(wd.sub("centroids.npy"))
    offsets = np.load(wd.sub("offsets.npy")) if route_with_offsets else None
    sizes = np.load(wd.sub("cluster_sizes.npy"))
    n_q = Q.shape[0]
    m = int(min(n_probes, centroids.shape[0]))

    t0 = time.time()
    labels = route(Q, centroids, offsets, m)
    probe_idx = np.full((n_q, m, k), -1, dtype=np.int64)
    probe_dist = np.full((n_q, m, k), np.inf, dtype=np.float32)

    # Visit clusters in order; each holds its queries' (row, probe rank) pairs.
    flat = labels.reshape(-1)
    order = np.argsort(flat, kind="stable")
    keys, starts = np.unique(flat[order], return_index=True)
    starts = np.append(starts, flat.shape[0])
    timings = {"route": time.time() - t0, "prepare": 0.0, "search": 0.0}
    # Saved indexes (prepare_partitions) are loaded; otherwise each cluster's
    # index is prepared here, which dominates the cost of a batch.
    prepared = wd.is_done("search")
    if prepared and index_kwds:
        raise ValueError("index_kwds apply when preparing; the saved indexes are used")
    for t, j in enumerate(keys):
        j = int(j)
        sel = order[starts[t] : starts[t + 1]]
        q_rows, ranks = sel // m, sel % m
        if sizes[j] == 0:
            continue
        t1 = time.time()
        if prepared:
            ids, index, vecs = _load_cluster_index(
                wd, j, read_rows=sel.shape[0] >= read_rows_from
            )
            small = index is None
        else:
            ids, vecs = _load_shard(wd, j, d)
            g_idx = np.load(wd.graph(j, "idx"))
            small = ids.shape[0] <= g_idx.shape[1] + 1
        k_eff = min(k, ids.shape[0])
        if small:
            vals = power_values(Q[q_rows], vecs)
            li, ld, _ = _row_top_s(vals, k_eff)
            timings["search"] += time.time() - t1
        else:
            if not prepared:
                index = _cluster_index(
                    vecs, ids, g_idx, np.load(wd.graph(j, "dist")),
                    config["random_state"] + j, n_jobs, index_kwds,
                )
                index.prepare()
            t2 = time.time()
            timings["prepare"] += t2 - t1
            li, ld = index.query(Q[q_rows], k=k_eff, epsilon=epsilon)
            ld = ld.astype(np.float32) ** 2
            timings["search"] += time.time() - t2
            del index
        probe_idx[q_rows, ranks, :k_eff] = np.where(li >= 0, ids[np.maximum(li, 0)], -1)
        probe_dist[q_rows, ranks, :k_eff] = ld
        if verbose:
            print(ts(), f"cluster {j}: {sel.shape[0]} queries, {ids.shape[0]} rows")

    idx, dist = merge_probes(probe_idx, probe_dist, k, metric)
    if verbose:
        print(ts(), "query timings", {a: round(b, 1) for a, b in timings.items()})
    if return_probe_results:
        return idx, dist, (probe_idx, probe_dist)
    return idx, dist


def merge_probes(probe_idx, probe_dist, k, metric="euclidean", n_probes=None):
    """Merge per-probe results (squared euclidean) into each query's top ``k``,
    using the first ``n_probes`` probes; distances are returned in ``metric``."""
    n_q, m, kk = probe_idx.shape
    m = m if n_probes is None else int(min(n_probes, m))
    h_idx, h_dist, _ = make_heap(n_q, k)
    rows = np.arange(n_q, dtype=np.int64)
    for r in range(m):
        _push_rows(
            h_dist,
            h_idx,
            rows,
            np.ascontiguousarray(probe_idx[:, r, :], dtype=np.int32),
            np.ascontiguousarray(probe_dist[:, r, :], dtype=np.float32),
        )
    deheap_sort(h_idx, h_dist)
    dist = h_dist.astype(np.float32)
    if metric == "euclidean":
        dist = np.sqrt(dist)
    elif metric == "cosine":
        dist = dist / 2.0
    return h_idx.astype(np.int64), dist
