"""k-NN queries against an out-of-core build, without holding its data in memory.

Two ways to search the rows of a :func:`~pynndescent.out_of_core.build_knn_graph`
run:

* *The global graph* (:func:`prepare_global`, :class:`GlobalIndex`): one search
  index over all rows, made from the build's final k-NN graph, with the rows
  memory-mapped from disk. One graph walk per query, and recall is not capped by
  routing. Searches start from the tree of the query's nearest cluster: the
  partition still routes, but only to pick a starting point. This is the better
  choice on one machine: on MSMARCO (8.8M x 1024, rows cached) it answered
  single queries 5-7 times faster than the partition at the same recall, in
  2.2 GB against 30, and its rows take a third of the disk (the partition stores
  each row once per cluster it was assigned to). With
  ``index_kwds={"quantization": "sq8"}`` the search runs on 8-bit codes held in
  memory and only the rerank reads rows, so it stays fast with the rows uncached.
* *The partition* (:func:`query_partitions`, :class:`PartitionIndex`): each
  cluster searched on its own, as when clusters live on different machines.

Partition search
----------------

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


def _existing_work_dir(work_dir):
    # _WorkDir creates its directories: a mistyped path must not leave any.
    if not os.path.isdir(work_dir):
        raise ValueError(f"{work_dir} is not a directory")
    return _WorkDir(work_dir)


def _map_rows(path, random_access=False):
    """The rows in ``path`` memory-mapped (copy-on-write, so searches see a
    writable array). ``random_access`` tells the system not to read ahead: a
    search reads scattered rows, and read-ahead fills memory with rows it will
    not use."""
    rows = np.load(path, mmap_mode="c")
    if random_access:
        import mmap

        if hasattr(mmap, "MADV_RANDOM"):
            rows._mmap.madvise(mmap.MADV_RANDOM)
    return rows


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
    wd = _existing_work_dir(work_dir)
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


def _load_cluster_index(wd, j, read_rows=False, random_access=False):
    """``(ids, index_or_None, rows)`` for a prepared cluster. ``rows`` are read
    into memory with one sequential read if ``read_rows``, else memory-mapped
    (copy-on-write, so the search sees a writable array)."""
    from pynndescent import NNDescent

    vecs_path, state_path = _search_paths(wd, j)
    ids = np.fromfile(wd.shard_ids(j), dtype=np.int64)
    rows = np.load(vecs_path) if read_rows else _map_rows(vecs_path, random_access)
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
    wd = _existing_work_dir(work_dir)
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


def _global_paths(wd, name):
    return wd.sub("global", "rows.npy"), wd.sub("global", f"{name}.pkl")


ENTRIES = ("routed", "sample", "tree")


def _entry_forest(index, entry, degrees, bounds, entry_sample, seed, verbose=False):
    """The search trees a global index's searches start from.

    * ``"tree"``: one hub tree over all rows, as ``prepare()`` builds it.
    * ``"routed"``: one small hub tree per cluster, over a sample of the rows
      whose first cluster it is, the hubs ranked by their in-degree in the whole
      graph. A search starts from the tree of the cluster nearest the query by
      power distance, the rule that assigned the rows (see
      :func:`pynndescent.search.make_cached_search_function`). Returns the
      nonempty clusters, one per tree.
    * ``"sample"``: one hub tree over the union of those samples.
    """
    from pynndescent.hub_tree import make_hub_search_tree
    from pynndescent.pynndescent_ import DEFAULT_SEARCH_TREE_LEAF_SIZE

    data = index._raw_data
    leaf_size = index.search_tree_leaf_size or DEFAULT_SEARCH_TREE_LEAF_SIZE
    depth = index.max_search_tree_depth or index.max_rptree_depth
    angular = index._angular_trees

    def tree_over(positions, tree_seed):
        tree = make_hub_search_tree(
            np.ascontiguousarray(data[positions]), None, leaf_size=leaf_size,
            max_depth=depth, angular=angular, seed=tree_seed,
            degrees=degrees[positions],
        )
        return tree._replace(indices=positions[tree.indices].astype(np.int32))

    if entry == "tree":
        return (
            make_hub_search_tree(
                data, None, leaf_size=leaf_size, max_depth=depth, angular=angular,
                seed=seed, degrees=degrees,
            ),
        ), None
    rng = np.random.default_rng(seed)
    samples = []
    clusters = []
    for j in range(bounds.shape[0] - 1):
        size = int(bounds[j + 1] - bounds[j])
        if size == 0:
            continue
        m = min(size, max(4 * leaf_size, int(round(entry_sample * size))))
        positions = bounds[j] + np.sort(rng.choice(size, m, replace=False))
        samples.append(positions.astype(np.int64))
        clusters.append(j)
    if entry == "sample":
        return (tree_over(np.concatenate(samples), seed),), None
    forest = tuple(tree_over(pos, seed + t) for t, pos in enumerate(samples))
    if verbose:
        n_nodes = sum(t.children.shape[0] for t in forest)
        print(ts(), f"global index: {len(forest)} routed trees, {n_nodes} nodes")
    return forest, np.array(clusters)


def _init_global_search_graph(
    index, entry="routed", bounds=None, entry_sample=0.05, verbose=False
):
    """The search graph and search trees of ``index``, as ``prepare()`` builds
    them, but with the rows left where they are: ``prepare()`` would reorder
    them in memory, and the rows of a global index are on disk, already in
    cluster order (which serves the same purpose). Returns the clusters of a
    routed forest's trees (see :func:`_entry_forest`)."""
    import numba
    from scipy.sparse import csr_array

    from pynndescent.pynndescent_ import FLOAT32_EPS, diversify_squared_euclidean
    from pynndescent.rp_trees import compute_global_degrees
    from pynndescent.search_graph import build_search_graph

    n_threads = numba.get_num_threads()
    if index.n_jobs not in (-1, None):
        numba.set_num_threads(index.n_jobs)
    try:
        data = index._raw_data
        rows, dists = index._neighbor_graph
        del index._neighbor_graph
        if verbose:
            print(ts(), f"global index: search trees ({entry})")
        index._search_forest, clusters = _entry_forest(
            index, entry, compute_global_degrees(rows), bounds, entry_sample,
            int(index.rng_state[0]), verbose,
        )
        if verbose:
            print(ts(), "global index: diversify")
        relax = np.float32(index.diversify_alpha) ** 2
        rows, dists = diversify_squared_euclidean(
            rows, dists, data, index.rng_state, index.diversify_prob, relax
        )
        dists[dists == 0.0] = FLOAT32_EPS
        max_degree = int(np.round(index.prune_degree_multiplier * index.n_neighbors))
        if verbose:
            print(ts(), "global index: search graph")
        indptr, indices, index._min_distance = build_search_graph(rows, dists, max_degree)
        del rows, dists
        n = data.shape[0]
        index._search_graph = csr_array(
            (np.ones(indices.shape[0], dtype=np.uint8), indices, indptr), shape=(n, n)
        )
        index._search_graph.has_sorted_indices = True
        index._visited = np.zeros(n // 8 + 1, dtype=np.uint8)
    finally:
        numba.set_num_threads(n_threads)
    return clusters


def prepare_global(
    work_dir,
    name="index",
    entry="routed",
    entry_sample=0.05,
    n_jobs=-1,
    index_kwds=None,
    verbose=False,
):
    """Prepare one search index over all rows of a build, from its final graph.

    Searching one graph costs one graph walk per query, where searching the
    partition costs one walk per probed cluster, and recall is not capped by
    routing. The index is an ordinary :class:`NNDescent` search index (search
    trees, diversified and symmetrised search graph) whose rows stay on disk:

    * the rows are written once to ``work_dir/global/rows.npy``, each from its
      first cluster's shard (so cosine rows are already normalized), ordered by
      that cluster, so graph neighbours sit close together on disk;
    * the build's final k-NN graph is renumbered to that order, and the search
      graph and trees are built from it with the rows memory-mapped;
    * the index is pickled without its rows to ``work_dir/global/{name}.pkl``.

    Searches start from the leaf of a search tree nearest the query. By default
    (``entry="routed"``) the partition routes: each query goes to its nearest
    cluster by power distance, and that cluster's tree, a small hub tree over a
    sample of its rows, gives the starting points. One hub tree over all rows
    (``entry="tree"``, as an in-memory index has) takes several GB for millions
    of rows, as each of its nodes holds a dense hyperplane.

    Memory is the graph and trees (and quantized codes, with
    ``index_kwds={"quantization": "sq8"}``, which then answer the search and
    leave only a rerank to the rows), plus whatever of the rows the operating
    system keeps cached. Load the index with :class:`GlobalIndex`.

    Parameters
    ----------
    work_dir: str
        Work directory of a completed :func:`build_knn_graph` run.
    name: str (default "index")
        Name of the index, so that indexes prepared with different settings
        can be kept side by side; they share the rows.
    entry: "routed", "sample" or "tree" (default "routed")
        Where searches start: the routed cluster's sample tree, one hub tree over
        the union of the clusters' samples, or one hub tree over all rows.
    entry_sample: float (default 0.05)
        Fraction of each cluster's rows in its sample tree (``"routed"`` and
        ``"sample"``); at least four leaves' worth.
    index_kwds: dict, optional
        Extra keyword arguments for the :class:`NNDescent` index, for instance
        ``pruning_degree_multiplier``, ``search_tree_leaf_size`` or
        ``quantization``.
    """
    from pynndescent import NNDescent

    wd = _existing_work_dir(work_dir)
    if not wd.is_done("final"):
        raise ValueError(f"{work_dir} holds no completed build")
    config = wd.read_json("config.json")
    graph_name = wd.read_json("final.json")["graph"]
    os.makedirs(wd.sub("global"), exist_ok=True)
    if entry not in ENTRIES:
        raise ValueError(f"entry must be one of {ENTRIES}")
    spec = {
        "index_kwds": index_kwds or {},
        "graph": graph_name,
        "entry": entry,
        "entry_sample": float(entry_sample),
    }
    marker = f"global/{name}"
    spec_path = wd.sub("global", f"{name}.spec.json")
    if os.path.exists(spec_path):
        with open(spec_path) as f:
            if json.load(f) != spec:
                wd.clear(marker)
    with open(spec_path, "w") as f:
        json.dump(spec, f)
    if wd.is_done(marker):
        return
    N, d = config["n_rows"], config["n_features"]
    t0 = time.time()

    # Rows in order of their first cluster, then by id.
    primary = np.asarray(np.load(wd.sub("labels.npy"), mmap_mode="r")[:, 0])
    order = np.argsort(primary, kind="stable").astype(np.int32)
    bounds = np.concatenate([[0], np.cumsum(np.bincount(primary, minlength=config["n_clusters"]))])
    rows_path, state_path = _global_paths(wd, name)
    if not wd.is_done("global/rows"):
        out = np.lib.format.open_memmap(rows_path, mode="w+", dtype=np.float32, shape=(N, d))
        for j in range(bounds.shape[0] - 1):
            if bounds[j + 1] == bounds[j]:
                continue
            ids, vecs = _load_shard(wd, j, d)
            mine = primary[ids] == j
            if not np.array_equal(ids[mine], order[bounds[j] : bounds[j + 1]]):
                raise RuntimeError(f"shard {j} does not hold its rows in id order")
            out[bounds[j] : bounds[j + 1]] = vecs[mine]
            del ids, vecs
        out.flush()
        del out
        wd.mark_done("global/rows")
        if verbose:
            print(ts(), f"global index: rows written ({time.time() - t0:.1f}s)")

    # The final graph, renumbered to the row order.
    position = np.empty(N, dtype=np.int32)
    position[order] = np.arange(N, dtype=np.int32)
    g_idx = np.load(wd.sub(f"{graph_name}_idx.npy"), mmap_mode="r")[order]
    g_dist = np.load(wd.sub(f"{graph_name}_dist.npy"), mmap_mode="r")[order]
    g_idx = np.where(g_idx >= 0, position[np.maximum(g_idx, 0)], -1).astype(np.int32)
    del position

    rows = np.load(rows_path, mmap_mode="r")
    kwds = dict(index_kwds or {})
    kwds.pop("n_iters", None)
    index = NNDescent(
        rows,
        metric="euclidean",
        n_neighbors=g_idx.shape[1],
        init_graph=g_idx,
        init_dist=g_dist,
        n_iters=0,
        random_state=config["random_state"],
        n_jobs=n_jobs,
        **kwds,
    )
    del g_idx, g_dist
    index.tree_init = True
    index._rp_forest = None
    clusters = _init_global_search_graph(
        index, entry=entry, bounds=bounds, entry_sample=entry_sample, verbose=verbose
    )
    if clusters is not None:
        centroids = np.load(wd.sub("centroids.npy")).astype(np.float32)
        offsets = (
            np.load(wd.sub("offsets.npy"))
            if os.path.exists(wd.sub("offsets.npy"))
            else np.zeros(centroids.shape[0])
        )
        index._route_centroids = np.ascontiguousarray(centroids[clusters])
        index._route_bias = (
            np.einsum("ij,ij->i", centroids, centroids) + offsets
        )[clusters].astype(np.float32)
    # Results are reported through _vertex_order: row i is build row order[i].
    index._vertex_order = order
    if verbose:
        print(ts(), "global index: search function")
    index.prepare()
    state = index.__getstate__()
    state["_raw_data"] = None
    with open(state_path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    wd.mark_done(marker)
    if verbose:
        print(ts(), f"global index prepared in {time.time() - t0:.1f}s")


class GlobalIndex:
    """Queries against the global search index of a build (see
    :func:`prepare_global`), with its rows memory-mapped.

    Parameters
    ----------
    work_dir: str
        Work directory where :func:`prepare_global` has run.
    name: str (default "index")
        The name the index was prepared under.
    read_rows: bool (default False)
        Read the rows into memory instead of memory-mapping them.
    random_access: bool (default True)
        Ask the system not to read ahead in the memory-mapped rows. Searches
        read scattered rows; read-ahead brings in neighbouring rows they will not
        use, which slows searches whose rows are not cached and evicts rows that
        are.
    parallel_batch_queries: bool (default True)
        Search a batch's queries in parallel. Single queries are faster without.
    """

    def __init__(
        self,
        work_dir,
        name="index",
        read_rows=False,
        random_access=True,
        parallel_batch_queries=True,
    ):
        from pynndescent import NNDescent

        wd = _existing_work_dir(work_dir)
        if not wd.is_done(f"global/{name}"):
            raise ValueError(f"{work_dir} has no global index {name!r}; run prepare_global")
        config = wd.read_json("config.json")
        self.metric = config["metric"]
        self.n_features = config["n_features"]
        rows_path, state_path = _global_paths(wd, name)
        rows = np.load(rows_path) if read_rows else _map_rows(rows_path, random_access)
        with open(state_path, "rb") as f:
            state = pickle.load(f)
        state["_raw_data"] = rows
        state["parallel_batch_queries"] = bool(parallel_batch_queries)
        self.index = NNDescent.__new__(NNDescent)
        self.index.__setstate__(state)

    def query(self, queries, k=10, epsilon=0.1):
        """``(indices, distances)`` of the ``k`` approximate nearest rows of each
        query: build row ids (int64) and distances in the build's metric."""
        Q = np.array(queries, dtype=np.float32, order="C", copy=True)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.n_features:
            raise ValueError(f"queries must have shape (n, {self.n_features})")
        if self.metric == "cosine":
            _normalize_rows(Q)
        idx, dist = self.index.query(Q, k=k, epsilon=epsilon)
        dist = np.asarray(dist, dtype=np.float32)
        if self.metric == "cosine":
            dist = dist**2 / 2.0
        return idx.astype(np.int64), dist


class PartitionIndex:
    """Query-at-a-time search of a build's partition, every cluster's prepared
    index (see :func:`prepare_partitions`) held in memory with its rows
    memory-mapped. :func:`query_partitions` serves batches with less memory;
    this serves queries one at a time, as a service would.

    Holds every cluster's search graph and tree (several times the global
    index's, as rows are spilled to several clusters), and the rows a search
    touches are spread over ``spill`` times the data.
    """

    def __init__(self, work_dir, route_with_offsets=True, random_access=True):
        wd = _existing_work_dir(work_dir)
        if not wd.is_done("search"):
            raise ValueError(f"{work_dir} has no saved search indexes; run prepare_partitions")
        config = wd.read_json("config.json")
        self.metric = config["metric"]
        self.n_features = config["n_features"]
        self.centroids = np.load(wd.sub("centroids.npy"))
        self.offsets = np.load(wd.sub("offsets.npy")) if route_with_offsets else None
        sizes = np.load(wd.sub("cluster_sizes.npy"))
        self.clusters = [
            _load_cluster_index(wd, j, random_access=random_access) if sizes[j] > 0 else None
            for j in range(sizes.shape[0])
        ]

    def query(self, queries, k=10, n_probes=4, epsilon=0.1):
        """As :meth:`GlobalIndex.query`, each query searched on its own in its
        ``n_probes`` clusters."""
        Q = np.array(queries, dtype=np.float32, order="C", copy=True)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.n_features:
            raise ValueError(f"queries must have shape (n, {self.n_features})")
        if self.metric == "cosine":
            _normalize_rows(Q)
        n_q = Q.shape[0]
        m = int(min(n_probes, self.centroids.shape[0]))
        labels = route(Q, self.centroids, self.offsets, m)
        probe_idx = np.full((n_q, m, k), -1, dtype=np.int64)
        probe_dist = np.full((n_q, m, k), np.inf, dtype=np.float32)
        for i in range(n_q):
            q = Q[i : i + 1]
            for r in range(m):
                entry = self.clusters[labels[i, r]]
                if entry is None:
                    continue
                ids, index, vecs = entry
                k_eff = min(k, ids.shape[0])
                if index is None:
                    li, ld, _ = _row_top_s(power_values(q, vecs), k_eff)
                else:
                    li, ld = index.query(q, k=k_eff, epsilon=epsilon)
                    ld = ld.astype(np.float32) ** 2
                probe_idx[i, r, :k_eff] = np.where(li[0] >= 0, ids[np.maximum(li[0], 0)], -1)
                probe_dist[i, r, :k_eff] = ld[0]
        return merge_probes(probe_idx, probe_dist, k, self.metric)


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
