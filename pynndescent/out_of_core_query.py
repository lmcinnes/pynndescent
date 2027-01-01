"""k-NN queries against an out-of-core build, without holding its data in memory.

Only open trusted work directories. Saved indexes contain Python pickles,
which can execute code when loaded. Keep these files private to the builder
and trusted readers.

Two ways to search the rows of a :func:`~pynndescent.out_of_core.build_knn_graph`
run:

* *The global graph* (:func:`prepare_global`, :class:`GlobalIndex`): one search
  index over all rows, made from the build's final k-NN graph and saved as
  files (rows, graph, trees, and codes with ``quantization``), which a
  :class:`GlobalIndex` loads into memory as far as its memory budget allows
  and memory-maps beyond it. One graph walk per query, and recall is not capped
  by routing. Searches start from the tree of the query's nearest cluster: the
  partition still routes, but only to pick a starting point. This is the better
  choice on one machine: on MSMARCO (8.8M x 1024, rows cached) it answered
  single queries 5-7 times faster than the partition at the same recall, in a
  small fraction of the memory, and its rows take a third of the disk (the
  partition stores each row once per cluster it was assigned to). With
  ``index_kwds={"quantization": "sq8"}`` (or ``"sq4"``, ``"sq4_rotated"``) the search runs on codes
  and only the rerank reads rows, so it stays fast with the rows uncached.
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
import re
import time

import numpy as np

from pynndescent.coarse import power_values, _row_top_s
from pynndescent.out_of_core import (
    SUPPORTED_METRICS,
    _WorkDir,
    _check_finite,
    _load_shard,
    _normalize_rows,
    _push_rows,
)
from pynndescent.utils import _check_count, deheap_sort, make_heap, ts


def _existing_work_dir(work_dir):
    # _WorkDir creates its directories: a mistyped path must not leave any.
    if not os.path.isdir(work_dir):
        raise ValueError(f"{work_dir} is not a directory")
    if any(os.path.islink(os.path.join(work_dir, part)) for part in ("global", "search")):
        raise ValueError("Index directories must not be symbolic links")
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
    m = min(_check_count("n_probes", n_probes), len(centroids))
    vals = power_values(_check_finite(queries), centroids, offsets=offsets)
    labels, _, _ = _row_top_s(vals, m)
    if np.any(labels < 0):
        raise ValueError("Could not route all queries to finite power distances")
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
        random_state=int(seed) % 2**32,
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
        wd.mark_done(name)
        if drop_shard_vectors:
            os.remove(wd.shard_vecs(j))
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
        Finite query rows with the same number of features as the indexed data.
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
    k = _check_count("k", k)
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
    t0 = time.time()
    labels = route(Q, centroids, offsets, n_probes)
    m = labels.shape[1]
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


class _CSRGraph:
    """A search graph as CSR arrays, int64 ``indptr`` and int32 ``indices``,
    either of them possibly memory-mapped. A global index searches these arrays
    as they are (``graph_layout="csr"``); a scipy sparse array would copy them
    and widen the indices to int64."""

    def __init__(self, indptr, indices):
        self.indptr = indptr
        self.indices = indices
        n = indptr.shape[0] - 1
        self.shape = (n, n)


ENTRIES = ("routed", "sample", "tree")
ROW_ORDERS = ("rcm", "cluster")

_TREE_FILES = ("hyperplanes", "offsets", "children", "indices")


def _global_dir(wd, name):
    # Names also form the spec and completion marker, next to shared row files.
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", name)
        or name.lower() in {f"rows_{order}" for order in ROW_ORDERS}
        or name.lower().endswith((".done", ".spec.json", ".npy"))
    ):
        raise ValueError("Invalid global index name. Use a single, non-reserved file name")
    path = wd.sub("global", name)
    if any(os.path.islink(path + ext) for ext in ("", ".done", ".spec.json")):
        raise ValueError("Global index paths must not be symbolic links")
    return path


def _read_spec(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _write_spec(path, spec):
    with open(path, "w") as f:
        json.dump(spec, f)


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
    them in memory, and the rows of a global index are on disk, already ordered
    so that graph neighbours sit close together (which serves the same purpose).
    The graph is kept as CSR arrays (see :class:`_CSRGraph`). Returns the
    clusters of a routed forest's trees (see :func:`_entry_forest`)."""
    import numba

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
            int(index.rng_state[0]) & 0x7FFFFFFF, verbose,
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
        index._search_graph = _CSRGraph(
            np.ascontiguousarray(indptr, dtype=np.int64),
            np.ascontiguousarray(indices, dtype=np.int32),
        )
        index._visited = np.zeros(data.shape[0] // 8 + 1, dtype=np.uint8)
    finally:
        numba.set_num_threads(n_threads)
    return clusters


def _cluster_rcm_order(order, bounds, g_idx, verbose=False):
    """``order`` with each cluster's rows (``order[bounds[j]:bounds[j+1]]``)
    reordered by reverse Cuthill-McKee on the cluster's part of the k-NN graph
    ``g_idx`` (rows and neighbours by build row id), so that rows a search reads
    together tend to share disk blocks."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    t0 = time.time()
    position = np.empty(order.shape[0], dtype=np.int64)
    position[order] = np.arange(order.shape[0])
    out = order.copy()
    for j in range(bounds.shape[0] - 1):
        a, b = int(bounds[j]), int(bounds[j + 1])
        m = b - a
        if m < 3:
            continue
        ids = order[a:b]
        nb = np.asarray(g_idx[np.sort(ids)])[np.argsort(np.argsort(ids))]
        local = np.where(nb >= 0, position[np.maximum(nb, 0)] - a, -1).ravel()
        keep = (local >= 0) & (local < m)
        src = np.repeat(np.arange(m), nb.shape[1])[keep]
        adj = csr_matrix(
            (np.ones(src.shape[0], dtype=np.int8), (src, local[keep])), shape=(m, m)
        )
        perm = reverse_cuthill_mckee((adj + adj.T).tocsr(), symmetric_mode=True)
        out[a:b] = ids[perm]
    if verbose:
        print(ts(), f"global rows: RCM order within clusters ({time.time() - t0:.1f}s)")
    return out


def _rows_files(wd, row_order):
    """The files of the global rows in ``row_order``: ``(rows, order, spec,
    marker)``. Each order has its own, so that writing the rows in one order
    never rewrites a file an index may have memory-mapped (which Windows does
    not allow), and indexes of both orders can be kept."""
    if row_order not in ROW_ORDERS:
        raise ValueError(f"row_order must be one of {ROW_ORDERS}, got {row_order!r}")
    return (
        wd.sub("global", f"rows_{row_order}.npy"),
        wd.sub("global", f"order_{row_order}.npy"),
        wd.sub("global", f"rows_{row_order}.spec.json"),
        f"global/rows_{row_order}",
    )


def _prepare_rows(wd, config, graph_name, row_order, verbose=False):
    """Write the rows of a global index in ``row_order``, once, to
    ``work_dir/global/rows_{row_order}.npy`` and their build row ids to
    ``global/order_{row_order}.npy``; return ``(order, bounds)``.

    Rows are grouped by their first cluster (``bounds[j]:bounds[j+1]`` are
    cluster j's), each from that cluster's shard (so cosine rows are already
    normalized). Within a cluster they are in build id order (``"cluster"``) or
    in reverse Cuthill-McKee order of the k-NN graph (``"rcm"``)."""
    rows_path, order_path, spec_path, marker = _rows_files(wd, row_order)
    N, d = config["n_rows"], config["n_features"]
    primary = np.asarray(np.load(wd.sub("labels.npy"), mmap_mode="r")[:, 0])
    counts = np.bincount(primary, minlength=config["n_clusters"])
    bounds = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    spec = {"graph": graph_name, "row_order": row_order}
    if wd.is_done(marker) and _read_spec(spec_path) == spec:
        return np.load(order_path), bounds
    wd.clear(marker)
    t0 = time.time()
    order = np.argsort(primary, kind="stable").astype(np.int32)
    if row_order == "rcm":
        g_idx = np.load(wd.sub(f"{graph_name}_idx.npy"), mmap_mode="r")
        order = _cluster_rcm_order(order, bounds, g_idx, verbose)
    position = np.empty(N, dtype=np.int64)
    position[order] = np.arange(N)
    out = np.lib.format.open_memmap(rows_path, mode="w+", dtype=np.float32, shape=(N, d))
    for j in range(bounds.shape[0] - 1):
        a, b = int(bounds[j]), int(bounds[j + 1])
        if b == a:
            continue
        ids, vecs = _load_shard(wd, j, d)
        mine = primary[ids] == j
        local = position[ids[mine]] - a
        covered = np.zeros(b - a, dtype=bool)
        covered[local] = True
        if local.shape[0] != b - a or not covered.all():
            raise RuntimeError(f"shard {j} does not hold each of its first-cluster rows once")
        block = np.empty((b - a, d), dtype=np.float32)
        block[local] = vecs[mine]
        out[a:b] = block
        del ids, vecs, block
    out.flush()
    del out
    np.save(order_path, order)
    _write_spec(spec_path, spec)
    wd.mark_done(marker)
    if verbose:
        print(ts(), f"global rows written ({time.time() - t0:.1f}s)")
    return order, bounds


def _write_codes(index, rows, path, verbose=False, block=65536):
    """Fit ``index``'s scalar quantizer (and projection) and write the codes of
    ``rows``, block by block, to ``path``; set them on the index, memory-mapped.

    The fit is the index's own (``_init_sq_search_function``), made without
    holding the rows or the codes in memory: the projection and clipped ranges
    are fitted on a sample, full ranges in a pass over the rows. Rows are padded
    and aligned as the integer-query search wants them, and their statistics
    saved, so loading the codes never reads them all."""
    from pynndescent.sq_encoding import rotation_weights
    from pynndescent.integer_dot import CODE_ALIGNMENT
    from pynndescent.kernels import select_kernel
    from pynndescent.quantized_search import (
        compute_code_statistics,
        encode,
        encode_rotated_sq4,
        fit_pca_projection,
        fit_scalar_quantizer,
        project_rows,
        quantizer_from_ranges,
    )

    t0 = time.time()
    bits = 8 if index.quantization == "sq8" else 4
    seed = int(index.rng_state[0]) & 0x7FFFFFFF
    N = rows.shape[0]
    projection = None
    if index.quantization_dims is not None:
        projection = fit_pca_projection(rows, index.quantization_dims, random_state=seed)

    def encoded(a, b):
        x = np.asarray(rows[a:b], dtype=np.float32)
        return x if projection is None else project_rows(x, *projection)

    clip = getattr(index, "_sq_clip_quantile", index._sq_clip_quantiles[bits])
    rotated = index.quantization == "sq4_rotated"
    dims = rows.shape[1] if projection is None else projection[1].shape[1]
    if clip and not rotated:
        rng = np.random.default_rng(seed)
        sample = np.sort(rng.choice(N, min(N, 100_000), replace=False))
        x = np.asarray(rows[sample], dtype=np.float32)
        x = x if projection is None else project_rows(x, *projection)
        offsets, scales = fit_scalar_quantizer(
            x, bits, sample_size=x.shape[0], clip_quantile=clip, random_state=seed
        )
    elif not rotated:
        lo = hi = None
        for a in range(0, N, block):
            x = encoded(a, a + block)
            lo = x.min(axis=0) if lo is None else np.minimum(lo, x.min(axis=0))
            hi = x.max(axis=0) if hi is None else np.maximum(hi, x.max(axis=0))
        offsets, scales = quantizer_from_ranges(lo, hi, bits)
    width = dims if bits == 8 else (dims + 1) // 2
    aligned = getattr(index, "_sq_integer_query", False) or getattr(
        index, "_sq_align_codes", False
    )
    if aligned:
        width = -(-width // CODE_ALIGNMENT) * CODE_ALIGNMENT
    codes = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(N, width))
    if rotated:
        index._sq_rotation = rotation_weights(dims, seed)
        offsets, scales, _ = encode_rotated_sq4(rows, index._sq_rotation, clip, out=codes)
    else:
        for a in range(0, N, block):
            c = encode(encoded(a, a + block), offsets, scales, bits)
            codes[a : a + c.shape[0], : c.shape[1]] = c
            if c.shape[1] < width:
                codes[a : a + c.shape[0], c.shape[1] :] = 0
    codes.flush()
    del codes
    codes = np.asarray(np.load(path, mmap_mode="r"))
    index._sq_codes = codes
    index._sq_offsets, index._sq_scales = offsets, scales
    index._sq_projection = projection
    if aligned:
        kernel = select_kernel(index._distance_func, rows)
        index._sq_code_statistics = compute_code_statistics(codes, scales, bits, kernel)
    if verbose:
        seconds = time.time() - t0
        print(ts(), f"global index: {index.quantization} codes written ({seconds:.1f}s)")


def _save_global_index(index, out_dir):
    """Save a prepared global index to ``out_dir``: its large arrays as ``.npy``
    files (the graph, the trees concatenated, the codes and their statistics),
    and the rest of its state, small, as ``state.pkl``. The rows and their
    order are the work directory's (see :func:`_rows_files`)."""
    state = index.__getstate__()
    graph = state.pop("_search_graph")
    np.save(os.path.join(out_dir, "graph_indptr.npy"), graph.indptr)
    np.save(os.path.join(out_dir, "graph_indices.npy"), graph.indices)
    forest = state.pop("_search_forest")
    node_counts = [np.asarray(tree[2]).shape[0] for tree in forest]
    point_counts = [np.asarray(tree[3]).shape[0] for tree in forest]
    bounds = np.zeros((len(forest) + 1, 2), dtype=np.int64)
    bounds[1:, 0] = np.cumsum(node_counts)
    bounds[1:, 1] = np.cumsum(point_counts)
    np.save(os.path.join(out_dir, "tree_bounds.npy"), bounds)
    np.save(os.path.join(out_dir, "tree_leaf_sizes.npy"), np.array([t[4] for t in forest]))
    for f, name in enumerate(_TREE_FILES):
        np.save(
            os.path.join(out_dir, f"tree_{name}.npy"),
            np.concatenate([np.asarray(tree[f]) for tree in forest]),
        )
    stats = state.pop("_sq_code_statistics", None)
    state["_has_code_statistics"] = stats is not None
    if stats is not None:
        np.save(os.path.join(out_dir, "code_means.npy"), stats[0])
        np.save(os.path.join(out_dir, "code_norms.npy"), stats[1])
    for key in ("_raw_data", "_vertex_order", "_visited", "_sq_codes", "_neighbor_graph"):
        state.pop(key, None)
    with open(os.path.join(out_dir, "state.pkl"), "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)


def prepare_global(
    work_dir,
    name="index",
    entry="routed",
    entry_sample=0.05,
    row_order="rcm",
    n_jobs=-1,
    index_kwds=None,
    verbose=False,
):
    """Prepare one search index over all rows of a build, from its final graph.

    Searching one graph costs one graph walk per query, where searching the
    partition costs one walk per probed cluster, and recall is not capped by
    routing. The index is an ordinary :class:`NNDescent` search index (search
    trees, diversified and symmetrised search graph), saved as files that
    :class:`GlobalIndex` loads into memory or memory-maps, as its memory budget
    allows:

    * the rows are written once to ``work_dir/global/rows_{row_order}.npy``,
      grouped by their first cluster and ordered within it so that rows a
      search reads together sit close together on disk (see ``row_order``);
      their build row ids are in ``global/order_{row_order}.npy``. Indexes of
      any name prepared with the same ``row_order`` share them;
    * the build's final k-NN graph is renumbered to that order, and the search
      graph and trees are built from it with the rows memory-mapped;
    * the index goes to ``work_dir/global/{name}/``: the search graph as CSR
      arrays, the search trees, with ``quantization`` the codes (fitted and
      written a block of rows at a time), and the rest of the index's state.

    Nothing here holds the rows or the codes in memory; the peak is a few
    copies of the k-NN graph.

    Searches start from the leaf of a search tree nearest the query. By default
    (``entry="routed"``) the partition routes: each query goes to its nearest
    cluster by power distance, and that cluster's tree, a small hub tree over a
    sample of its rows, gives the starting points. One hub tree over all rows
    (``entry="tree"``, as an in-memory index has) takes several GB for millions
    of rows, as each of its nodes holds a dense hyperplane.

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
    row_order: "rcm" or "cluster" (default "rcm")
        Order of the rows within a cluster: reverse Cuthill-McKee on the
        cluster's part of the k-NN graph, which puts graph neighbours in nearby
        rows, or build id order (``"cluster"``). On MSMARCO a search reads
        15-35% fewer disk blocks of codes and graph in RCM order. Each order
        has its own copy of the rows, written by the first index that uses it.
    index_kwds: dict, optional
        Extra keyword arguments for the :class:`NNDescent` index, for instance
        ``pruning_degree_multiplier``, ``search_tree_leaf_size``,
        ``quantization`` ("sq8", "sq4" or "sq4_rotated": searches then run on the codes and
        only the rerank reads rows) and ``quantization_dims``. Rotated SQ4
        supports full dimensions only.
    """
    from pynndescent import NNDescent

    wd = _existing_work_dir(work_dir)
    if not wd.is_done("final"):
        raise ValueError(f"{work_dir} holds no completed build")
    out_dir = _global_dir(wd, name)
    config = wd.read_json("config.json")
    graph_name = wd.read_json("final.json")["graph"]
    if graph_name not in ("merged", "refined"):
        raise ValueError("Invalid graph in final.json")
    os.makedirs(wd.sub("global"), exist_ok=True)
    if entry not in ENTRIES:
        raise ValueError(f"entry must be one of {ENTRIES}")
    kwds = dict(index_kwds or {})
    kwds.pop("n_iters", None)
    if kwds.get("quantization") not in (None, "sq8", "sq4", "sq4_rotated"):
        raise ValueError("a global index supports quantization None, 'sq8', 'sq4' or 'sq4_rotated'")
    if kwds.get("rerank_precision", "float32") != "float32":
        raise ValueError("a global index reranks from its float32 rows")
    spec = {
        "index_kwds": index_kwds or {},
        "graph": graph_name,
        "entry": entry,
        "entry_sample": float(entry_sample),
        "row_order": row_order,
    }
    marker = f"global/{name}"
    spec_path = wd.sub("global", f"{name}.spec.json")
    t0 = time.time()
    order, bounds = _prepare_rows(wd, config, graph_name, row_order, verbose)
    if wd.is_done(marker) and _read_spec(spec_path) == spec:
        return
    wd.clear(marker)
    os.makedirs(out_dir, exist_ok=True)

    # The final graph, renumbered to the row order.
    N = config["n_rows"]
    position = np.empty(N, dtype=np.int32)
    position[order] = np.arange(N, dtype=np.int32)
    g_idx = np.load(wd.sub(f"{graph_name}_idx.npy"), mmap_mode="r")[order]
    g_dist = np.load(wd.sub(f"{graph_name}_dist.npy"), mmap_mode="r")[order]
    g_idx = np.where(g_idx >= 0, position[np.maximum(g_idx, 0)], -1).astype(np.int32)
    del position

    rows = np.load(_rows_files(wd, row_order)[0], mmap_mode="r")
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
    index._vertex_order = np.asarray(order, dtype=np.int32)
    index._graph_layout = "csr"
    index._compile_search = False
    if index.quantization is not None:
        _write_codes(index, rows, os.path.join(out_dir, "codes.npy"), verbose)
    _save_global_index(index, out_dir)
    _write_spec(spec_path, spec)
    wd.mark_done(marker)
    if verbose:
        print(ts(), f"global index prepared in {time.time() - t0:.1f}s")


def _npy_nbytes(path):
    return int(np.load(path, mmap_mode="r").nbytes)


def _resident_fraction(array, sample=1024, seed=None):
    """Fraction of the pages of a memory-mapped ``array`` that are in memory
    (``mincore`` of ``sample`` pages drawn at random: asking about every page of
    a large file takes a long time), or None where that cannot be asked
    (Windows)."""
    import ctypes
    import mmap
    import sys

    if sys.platform.startswith("win") or array.nbytes == 0:
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    page = mmap.PAGESIZE
    start = array.ctypes.data - array.ctypes.data % page
    n_pages = -(-(array.ctypes.data + array.nbytes - start) // page)
    rng = np.random.default_rng(seed)
    pages = rng.choice(n_pages, sample, replace=False) if n_pages > sample else range(n_pages)
    vec = ctypes.create_string_buffer(1)
    resident = 0
    count = 0
    for p in pages:
        if libc.mincore(ctypes.c_void_p(start + int(p) * page), ctypes.c_size_t(page), vec):
            return None
        resident += vec.raw[0] & 1
        count += 1
    return resident / count


class GlobalIndex:
    """Queries against the global search index of a build (see
    :func:`prepare_global`), held in memory as far as ``memory_budget`` allows
    and memory-mapped beyond it.

    A search reads, per query, the search trees once, the graph row of each
    vertex it expands (tens to hundreds), and the vector (code, or row for an
    exact index) of each neighbour it scores (several times as many); an sq8 or
    sq4 index then reads the rows of its rerank candidates. Within the budget
    these are loaded into memory, most read per byte first: the trees (always),
    the graph offsets, the graph, the row order, the codes, and the rows. What
    does not fit is memory-mapped, so that the system reads it from disk as
    searches touch it (and caches it while memory allows); queries that read
    from disk are limited by the latency of those reads.

    Parameters
    ----------
    work_dir: str
        Work directory where :func:`prepare_global` has run.
    name: str (default "index")
        The name the index was prepared under.
    memory_budget: int or None (default None)
        Bytes of the index to load into memory. None loads everything but the
        rows, which are memory-mapped (as if the budget were their size short
        of everything).
    random_access: bool (default True)
        Ask the system not to read ahead in what is memory-mapped. Searches
        read scattered rows; read-ahead brings in neighbouring rows they will not
        use, which slows searches whose rows are not cached and evicts rows that
        are.
    parallel_batch_queries: bool (default True)
        Search a batch's queries in parallel. Single queries are faster without.
    prefetch: True, False or "auto" (default "auto")
        Whether searches ask the system to read ahead (``madvise``) the rows,
        codes and graph rows they are about to use from memory-mapped parts, so
        that those reads overlap instead of following one another: on MSMARCO
        this made searches whose rows were not cached two to three times
        faster. But each hint costs a system call, which halves the speed of
        searches whose reads are cached anyway, and which of the two a stream
        of queries meets depends on the queries (similar queries reuse cached
        rows) as much as on how much of the file is cached. With ``"auto"``,
        parts at least 99% in memory get no hints; for the others, every
        ``prefetch_check`` queries the next ``prefetch_trial`` queries alternate
        between hints and none, and the faster per query is kept. No effect on
        Windows.
    prefetch_check: int (default 1000)
        Queries between trials, with ``prefetch="auto"``.
    prefetch_trial: int (default 64)
        Queries in a trial, half with hints and half without.
    beam_width: int (default 1)
        Frontier vertices a search expands together (see
        ``pynndescent.search.HINT_BEAM``): their reads from disk then overlap,
        so a search waits once per group of vertices instead of once per
        vertex. Changes the answers (a best-first search is 1), and costs some
        extra work when what is read is cached.

    Attributes
    ----------
    placement: dict
        For each part of the index ("trees", "graph_indptr", "graph_indices",
        "vertex_order", "code_norms", "codes", "rows"; the last three only as
        they apply), "memory" or "mapped".
    memory_bytes: int
        Bytes of the index loaded into memory.
    prefetching: dict
        For each memory-mapped part searched ("rows", "codes",
        "graph_indices"), whether searches read ahead in it now.
    """

    def __init__(
        self,
        work_dir,
        name="index",
        memory_budget=None,
        random_access=True,
        parallel_batch_queries=True,
        prefetch="auto",
        prefetch_check=1000,
        prefetch_trial=64,
        beam_width=1,
    ):
        from pynndescent import NNDescent

        if not (prefetch is True or prefetch is False or prefetch == "auto"):
            raise ValueError(f"prefetch must be True, False or 'auto', got {prefetch!r}")
        wd = _existing_work_dir(work_dir)
        d = _global_dir(wd, name)
        if not wd.is_done(f"global/{name}"):
            raise ValueError(f"{work_dir} has no global index {name!r}; run prepare_global")
        spec = _read_spec(wd.sub("global", f"{name}.spec.json")) or {}
        rows_path, order_path, rows_spec_path, rows_marker = _rows_files(
            wd, spec.get("row_order", "rcm")
        )
        rows_spec = _read_spec(rows_spec_path)
        if not wd.is_done(rows_marker) or rows_spec != {
            "graph": spec.get("graph"), "row_order": spec.get("row_order")
        }:
            raise ValueError(
                f"the rows of {work_dir} have been rewritten since global index "
                f"{name!r} was prepared; run prepare_global again"
            )
        config = wd.read_json("config.json")
        self.metric = config["metric"]
        self.n_features = config["n_features"]
        with open(os.path.join(d, "state.pkl"), "rb") as f:
            state = pickle.load(f)

        # The trees are always in memory: the search stacks them into one set of
        # arrays (padded to the largest tree, but untouched padding takes no
        # memory), and these are only views of the files.
        tree_parts = [
            np.load(os.path.join(d, f"tree_{part}.npy"), mmap_mode="r")
            for part in _TREE_FILES
        ]
        bounds = np.load(os.path.join(d, "tree_bounds.npy"))
        leaf_sizes = np.load(os.path.join(d, "tree_leaf_sizes.npy"))
        forest = tuple(
            (
                tree_parts[0][bounds[t, 0] : bounds[t + 1, 0]],
                tree_parts[1][bounds[t, 0] : bounds[t + 1, 0]],
                tree_parts[2][bounds[t, 0] : bounds[t + 1, 0]],
                tree_parts[3][bounds[t, 1] : bounds[t + 1, 1]],
                int(leaf_sizes[t]),
            )
            for t in range(bounds.shape[0] - 1)
        )
        n_rows = config["n_rows"]
        fixed = sum(int(p.nbytes) for p in tree_parts) + n_rows // 8 + 1

        parts = [
            ("graph_indptr", os.path.join(d, "graph_indptr.npy")),
            ("graph_indices", os.path.join(d, "graph_indices.npy")),
            ("vertex_order", order_path),
        ]
        if state.get("quantization") is not None:
            if state.pop("_has_code_statistics", False):
                parts.append(("code_norms", os.path.join(d, "code_norms.npy")))
            parts.append(("codes", os.path.join(d, "codes.npy")))
        parts.append(("rows", rows_path))
        remaining = None if memory_budget is None else float(memory_budget) - fixed
        self.placement = {"trees": "memory"}
        self.memory_bytes = fixed
        arrays = {}
        for key, path in parts:
            size = _npy_nbytes(path)
            if remaining is None:
                in_memory = key != "rows"
            else:
                in_memory = size <= remaining
            if in_memory:
                arrays[key] = np.load(path)
                self.memory_bytes += size
                if remaining is not None:
                    remaining -= size
            else:
                arrays[key] = np.asarray(_map_rows(path, random_access))
            self.placement[key] = "memory" if in_memory else "mapped"

        state["_raw_data"] = arrays["rows"]
        state["_search_graph"] = _CSRGraph(arrays["graph_indptr"], arrays["graph_indices"])
        state["_search_forest"] = forest
        state["_vertex_order"] = arrays["vertex_order"]
        state["_visited"] = np.zeros(n_rows // 8 + 1, dtype=np.uint8)
        if "codes" in arrays:
            state["_sq_codes"] = arrays["codes"]
            if "code_norms" in arrays:
                state["_sq_code_statistics"] = (
                    np.load(os.path.join(d, "code_means.npy")),
                    arrays["code_norms"],
                )
        state["parallel_batch_queries"] = bool(parallel_batch_queries)
        self.index = NNDescent.__new__(NNDescent)
        self.index.__setstate__(state)

        from pynndescent.search import HINT_BEAM, HINT_CODES, HINT_GRAPH, HINT_ROWS

        self.prefetch = prefetch
        self.prefetch_check = int(prefetch_check)
        self.prefetch_trial = max(2, int(prefetch_trial))
        self._hinted = {
            part: (hint, arrays[part])
            for part, hint in (
                ("rows", HINT_ROWS), ("codes", HINT_CODES), ("graph_indices", HINT_GRAPH)
            )
            if self.placement.get(part) == "mapped"
        }
        self._candidates = []
        self._trial = None
        self.prefetching = {part: False for part in self._hinted}
        if prefetch == "auto":
            self._start_trial()
        else:
            self._set_hints(list(self._hinted), bool(prefetch))
        self.beam_width = int(min(max(beam_width, 1), 255))
        self.index._search_function.hints[HINT_BEAM] = self.beam_width

    def _set_hints(self, parts, on):
        hints = self.index._search_function.hints
        for part in self._hinted:
            value = bool(on) and part in parts
            hints[self._hinted[part][0]] = value
            self.prefetching[part] = value

    def _start_trial(self):
        """With ``prefetch="auto"``: the parts that may need hints (those not
        almost all in memory), and a trial of hints on them, if any."""
        self._since_check = 0
        self._candidates = []
        for part, (_, array) in self._hinted.items():
            resident = _resident_fraction(array)
            if resident is not None and resident < 0.99:
                self._candidates.append(part)
        self._trial = {True: [0.0, 0], False: [0.0, 0]} if self._candidates else None
        self._set_hints(self._candidates, False)

    def _search(self, Q, k, epsilon, expansion_budget):
        if self.prefetch != "auto" or not self._hinted:
            return self.index.query(Q, k=k, epsilon=epsilon, expansion_budget=expansion_budget)
        if self._trial is None:
            self._since_check += Q.shape[0]
            if self._since_check >= self.prefetch_check:
                self._start_trial()
            if self._trial is None:
                return self.index.query(Q, k=k, epsilon=epsilon, expansion_budget=expansion_budget)
        trial = self._trial
        # Alternate, so that both settings meet the same conditions.
        on = trial[True][1] <= trial[False][1]
        self._set_hints(self._candidates, on)
        t0 = time.perf_counter()
        result = self.index.query(Q, k=k, epsilon=epsilon, expansion_budget=expansion_budget)
        trial[on][0] += time.perf_counter() - t0
        trial[on][1] += Q.shape[0]
        half = self.prefetch_trial // 2
        if trial[True][1] >= half and trial[False][1] >= half:
            faster = trial[True][0] / trial[True][1] < trial[False][0] / trial[False][1]
            self._set_hints(self._candidates, faster)
            self._trial = None
            self._since_check = 0
        return result

    def query(self, queries, k=10, epsilon=0.1, *, expansion_budget=None):
        """``(indices, distances)`` of the ``k`` approximate nearest rows of each
        query: build row ids (int64) and distances in the build's metric.
        For SQ indexes an optional positive expansion budget replaces epsilon.
        """
        Q = np.array(queries, dtype=np.float32, order="C", copy=True)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.n_features:
            raise ValueError(f"queries must have shape (n, {self.n_features})")
        _check_finite(Q)
        if self.metric == "cosine":
            _normalize_rows(Q)
        idx, dist = self._search(Q, k, epsilon, expansion_budget)
        dist = np.asarray(dist, dtype=np.float32)
        if self.metric in ("sqeuclidean", "cosine"):
            dist = dist**2
            if self.metric == "cosine":
                dist *= 0.5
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
        k = _check_count("k", k)
        labels = route(Q, self.centroids, self.offsets, n_probes)
        m = labels.shape[1]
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
    k = _check_count("k", k)
    if probe_idx.ndim != 3 or probe_dist.shape != probe_idx.shape:
        raise ValueError("probe_idx and probe_dist must have matching 3-D shapes")
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported metric: {metric!r}")
    metric = SUPPORTED_METRICS[metric]
    n_q, m, _ = probe_idx.shape
    if n_probes is not None:
        m = min(_check_count("n_probes", n_probes), m)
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
