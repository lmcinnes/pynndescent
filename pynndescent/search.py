"""Disk-cached graph search for dense float32 data.

Historically the search function was compiled as a closure over each index's
data, graph and tree, so that a call passed almost nothing and the compiled code
could treat those arrays as constants. The cost was a fresh compilation of the
search function in every ``prepare()``.

The functions here are compiled once, cached on disk, and shared by every index
whose distance is squared euclidean or alternative dot on dense float32 data.
They are the default search path (``NNDescent.prepare(compile_search=False)``);
``compile_search=True`` still compiles the per-index closure. Several things
keep them as fast as the closure:

* the data, graph and tree arrays are typed read-only, which lets LLVM assume
  that writes to the result heaps and visited bitset never alias them, as it can
  for a closure's captured constants;
* the index's arrays and settings travel as a single structref, and one
  function is compiled per distance kernel, so the kernel is a compile-time
  constant as it is in the closure;
* queries call the compiled entry point for the one exact signature directly,
  skipping the dispatcher's per-argument type resolution (which would otherwise
  cost one to two microseconds per single-vector query). Argument types are
  fixed when the search function is built, and query() validates the query;
* the seed heap is a pair of arrays rather than a list of tuples, so pushes
  and pops involve no reference counting.
"""
import functools

import numba
import numpy as np
from numba import types
from numba.experimental import structref

from pynndescent.distances import (
    alternative_dot,
    proxy_inner_product_query,
    squared_euclidean,
)
from pynndescent.kernels import (
    KERNEL_ALT_DOT,
    KERNEL_PROXY_IP_QUERY,
    KERNEL_SQEUCLIDEAN,
    four_distances_at,
)
from pynndescent.rp_trees import select_side
from pynndescent.utils import (
    check_and_mark_visited,
    make_heap,
    mark_visited,
    advise_rows,
    prefetch_item,
    prefetch_row,
    query_rng_state,
    simple_heap_push,
    siftdown,
    tau_rand_int,
)


def _array(dtype, ndim, readonly=False):
    return types.Array(dtype, ndim, "C", readonly=readonly)


_HEAP_TYPE = types.Tuple(
    (_array(types.int32, 2), _array(types.float32, 2), _array(types.uint8, 2))
)

# The index's arrays and settings travel as one structref. Converting each
# array argument on every call costs about 40ns per array; a structref is a
# single pointer however many arrays it holds, so a single-query call costs no
# more than calling a closure over the same arrays.
@structref.register
class SearchIndexType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


class SearchIndex(structref.StructRefProxy):
    pass


_SEARCH_INDEX_FIELDS = [
    "data",
    "adjacency",
    "graph_indptr",
    "graph_indices",
    "tree_hyperplanes",
    "tree_offsets",
    "tree_children",
    "tree_indices",
    "n_search_trees",
    "tree_leaf_budget",
    "n_neighbors",
    "min_distance",
    "normalize_query",
    "tree_normalize_query",
    "kernel",
    "prefetch_lines",
    "adjacency_lines",
    "route_centroids",
    "route_bias",
    "hints",
    "page_size",
]
structref.define_proxy(SearchIndex, SearchIndexType, _SEARCH_INDEX_FIELDS)


@numba.njit(inline="always", fastmath=True)
def _distance(kernel, x, y, query_inv_norm):
    if kernel == KERNEL_SQEUCLIDEAN:
        return squared_euclidean(x, y)
    if kernel == KERNEL_PROXY_IP_QUERY:
        return proxy_inner_product_query(x, y, query_inv_norm)
    return alternative_dot(x, y)


@numba.njit(inline="always", locals={"node": types.uint32})
def _tree_leaf(point, tree_num, tree_hyperplanes, tree_offsets, tree_children, rng_state):
    node = 0
    while tree_children[tree_num, node, 0] > 0:
        side = select_side(
            tree_hyperplanes[tree_num, node], tree_offsets[tree_num, node], point, rng_state
        )
        if side == 0:
            node = tree_children[tree_num, node, 0]
        else:
            node = tree_children[tree_num, node, 1]
    return -tree_children[tree_num, node, 0], -tree_children[tree_num, node, 1]


@numba.njit(fastmath=True)
def _tree_spill_leaves(
    point, rng_state, leaves, tree_hyperplanes, tree_offsets, tree_children, leaf_budget,
    tree_num=0,
):
    """Best-first descent of one tree, collecting up to leaf_budget leaves."""
    max_tree_nodes = tree_children.shape[1]
    frontier_priorities = np.empty(max_tree_nodes, dtype=np.float32)
    frontier_nodes = np.empty(max_tree_nodes, dtype=np.int32)
    frontier_size = 1
    frontier_priorities[0] = 0.0
    frontier_nodes[0] = 0
    leaf_count = 0
    while leaf_count < leaf_budget and frontier_size > 0:
        best = 0
        for frontier_index in range(1, frontier_size):
            if frontier_priorities[frontier_index] < frontier_priorities[best]:
                best = frontier_index
        priority = frontier_priorities[best]
        node = frontier_nodes[best]
        frontier_size -= 1
        frontier_priorities[best] = frontier_priorities[frontier_size]
        frontier_nodes[best] = frontier_nodes[frontier_size]
        if tree_children[tree_num, node, 0] <= 0:
            leaves[leaf_count, 0] = -tree_children[tree_num, node, 0]
            leaves[leaf_count, 1] = -tree_children[tree_num, node, 1]
            leaf_count += 1
            continue
        margin = tree_offsets[tree_num, node]
        for dimension in range(point.shape[0]):
            margin += tree_hyperplanes[tree_num, node, dimension] * point[dimension]
        if abs(margin) < 1.0e-8:
            primary_side = np.abs(tau_rand_int(rng_state)) % 2
        elif margin > 0.0:
            primary_side = 0
        else:
            primary_side = 1
        alternate_side = 1 - primary_side
        frontier_priorities[frontier_size] = priority
        frontier_nodes[frontier_size] = tree_children[tree_num, node, primary_side]
        frontier_size += 1
        frontier_priorities[frontier_size] = max(priority, abs(margin))
        frontier_nodes[frontier_size] = tree_children[tree_num, node, alternate_side]
        frontier_size += 1
    return leaf_count


@numba.njit(inline="always")
def _prefetch_neighbours(adjacency, graph_indptr, graph_indices, vertex, n_lines):
    """Prefetch the neighbour list of ``vertex`` (``n_lines`` cache lines of a
    padded row; the start and end of a CSR row)."""
    if adjacency.shape[0] > 0:
        prefetch_row(adjacency, vertex, n_lines)
    else:
        start = graph_indptr[vertex]
        end = graph_indptr[vertex + 1]
        if end > start:
            prefetch_item(graph_indices, start)
            prefetch_item(graph_indices, end - 1)


# What a search asks the system to read ahead (madvise MADV_WILLNEED) before it
# reads it, so that reads from memory-mapped files overlap instead of faulting
# one at a time: ``hints[HINT_ROWS]`` the rows (vectors) it is about to score or
# rerank, ``hints[HINT_CODES]`` the codes, ``hints[HINT_GRAPH]`` the neighbour
# list it expands next (CSR graphs only). Hints cost a system call each, which
# is wasted on what is in memory already, so they are off unless switched on.
#
# ``hints[HINT_BEAM]`` is not a hint but a setting of the search, kept with the
# hints so that it too can be changed between calls: how many frontier vertices
# it expands together (0 or 1: one, a best-first search). Expanding the best
# few vertices still within the distance bound together, it gathers all their
# unvisited neighbours, reads ahead for all of them at once and only then
# scores them, so a search reading from disk waits once per group instead of
# once per vertex. It expands vertices a best-first search might not, so
# results change, usually towards higher recall for more work.
HINT_ROWS, HINT_CODES, HINT_GRAPH, HINT_BEAM = 0, 1, 2, 3
N_HINTS = 4


def default_hints():
    """No read-ahead hints, and the page size, for a new search index."""
    import mmap

    return np.zeros(N_HINTS, dtype=np.uint8), np.int64(mmap.PAGESIZE)


@numba.njit(inline="always")
def _advise_neighbours(adjacency, graph_indptr, graph_indices, vertex, page_size):
    """Read ahead the CSR neighbour list of ``vertex``."""
    if adjacency.shape[0] == 0:
        start = graph_indptr[vertex]
        end = graph_indptr[vertex + 1]
        if end > start:
            advise_rows(graph_indices, start, end - start, page_size)


@numba.njit(inline="always", fastmath=True)
def _routed_trees(point, route_centroids, route_bias, n_search_trees):
    """The range of trees a search starts from: all of them, or, for a routed
    forest (one tree per cluster of a partition), the tree of the cluster with
    the least power distance ``route_bias[c] - 2 point . route_centroids[c]``
    (``route_bias[c]`` is ``|c|**2`` plus the cluster's offset)."""
    if route_centroids.shape[0] == 0:
        return 0, n_search_trees
    best = 0
    best_value = np.inf
    for c in range(route_centroids.shape[0]):
        dot = np.float32(0.0)
        for t in range(point.shape[0]):
            dot += point[t] * route_centroids[c, t]
        value = route_bias[c] - 2.0 * dot
        if value < best_value:
            best_value = value
            best = c
    return best, best + 1


# A search marks the vertices it has scored in a visited bitset (n / 8 bytes)
# and leaves it clear when it returns, by clearing the bytes of the vertices it
# marked, which it records (up to MARKED_CAPACITY of them; past that it clears
# the whole bitset). Zeroing the bitset for every query instead costs n / 8
# bytes of writes per query: 1 MB for 9 million rows, 125 MB for a billion.
MARKED_CAPACITY = 8192


@numba.njit(inline="always")
def _visit(visited, candidate, marked):
    """Mark ``candidate`` visited; True if it was not already. Newly marked
    candidates are recorded in ``marked[1:]``, their count in ``marked[0]``."""
    if check_and_mark_visited(visited, candidate) != 0:
        return False
    n = marked[0] + 1
    if n < marked.shape[0]:
        marked[n] = candidate
    marked[0] = n
    return True


@numba.njit(inline="always")
def _clear_visited(visited, marked):
    """Clear what ``_visit`` marked, leaving ``visited`` all zero."""
    n = marked[0]
    if n >= marked.shape[0]:
        visited[:] = 0
    else:
        for j in range(1, n + 1):
            visited[marked[j] >> 3] = 0
    marked[0] = 0


# The seed (frontier) min-heap is held in a pair of arrays, ordered by
# (distance, index) as heapq orders tuples, so the search visits vertices in
# the same order heapq would; it avoids the reflected list's per-item overhead.
SEED_CAPACITY = 1024


@numba.njit(inline="always")
def _seed_push(seed_d, seed_i, n_seeds, d, candidate):
    """Push (d, candidate) onto the heap ``seed_d/seed_i[:n_seeds]``; return its size."""
    j = n_seeds
    while j > 0:
        parent = (j - 1) >> 1
        parent_d = seed_d[parent]
        if parent_d < d or (parent_d == d and seed_i[parent] < candidate):
            break
        seed_d[j] = parent_d
        seed_i[j] = seed_i[parent]
        j = parent
    seed_d[j] = d
    seed_i[j] = candidate
    return n_seeds + 1


@numba.njit(inline="always")
def _seed_pop(seed_d, seed_i, n_seeds):
    """Remove the heap's root; return its new size.

    As heapq does, the hole left at the root moves down to a leaf along the
    smaller children, and the last entry is then sifted up from there.
    """
    n_seeds -= 1
    d = seed_d[n_seeds]
    candidate = seed_i[n_seeds]
    j = 0
    child = 1
    while child < n_seeds:
        right = child + 1
        if right < n_seeds and (
            seed_d[right] < seed_d[child]
            or (seed_d[right] == seed_d[child] and seed_i[right] < seed_i[child])
        ):
            child = right
        seed_d[j] = seed_d[child]
        seed_i[j] = seed_i[child]
        j = child
        child = 2 * j + 1
    while j > 0:
        parent = (j - 1) >> 1
        parent_d = seed_d[parent]
        if parent_d < d or (parent_d == d and seed_i[parent] < candidate):
            break
        seed_d[j] = parent_d
        seed_i[j] = seed_i[parent]
        j = parent
    seed_d[j] = d
    seed_i[j] = candidate
    return n_seeds


@numba.njit
def _grow_seeds(seed_d, seed_i, n_seeds, needed):
    capacity = seed_d.shape[0]
    while capacity < needed:
        capacity *= 2
    new_d = np.empty(capacity, dtype=np.float32)
    new_i = np.empty(capacity, dtype=np.int32)
    new_d[:n_seeds] = seed_d[:n_seeds]
    new_i[:n_seeds] = seed_i[:n_seeds]
    return new_d, new_i


@numba.njit(inline="always")
def _distance_bound(heap_priorities, heap_indices, epsilon, min_distance):
    """Search radius: the worst retained distance, relaxed by epsilon.

    Until the result heap is full its root is an empty slot (index -1 and an
    infinite priority) and there is no bound; returning that priority directly
    avoids computing epsilon * inf, which is NaN (ending the search) when
    epsilon is 0.
    """
    top = heap_priorities[0]
    if heap_indices[0] < 0:
        return top
    return top + epsilon * (top - min_distance)


@numba.njit(
    inline="always",
    fastmath=True,
    locals={
        "candidate": types.int32,
        "vertex": types.int32,
        "d": types.float32,
        "d_vertex": types.float32,
        "distance_bound": types.float32,
    },
)
def _search_one(
    current_query,
    query_inv_norm,
    tree_current_query,
    heap_priorities,
    heap_indices,
    k,
    epsilon,
    visited,
    rng_state,
    data,
    adjacency,
    graph_indptr,
    graph_indices,
    tree_hyperplanes,
    tree_offsets,
    tree_children,
    tree_indices,
    n_search_trees,
    tree_leaf_budget,
    n_neighbors,
    min_distance,
    kernel,
    prefetch_lines,
    adjacency_lines,
    route_centroids,
    route_bias,
    hints,
    page_size,
    csr,
):
    marked = np.empty(MARKED_CAPACITY, dtype=np.int32)
    marked[0] = 0
    seed_d = np.empty(SEED_CAPACITY, dtype=np.float32)
    seed_i = np.empty(SEED_CAPACITY, dtype=np.int32)
    n_seeds = 0

    # Initialise from all retained trees (or several leaves of the first tree),
    # or from the routed cluster's tree
    first_tree, last_tree = _routed_trees(
        tree_current_query, route_centroids, route_bias, n_search_trees
    )
    n_initial_points = 0
    if tree_leaf_budget == 1:
        for tree_num in range(first_tree, last_tree):
            leaf_start, leaf_end = _tree_leaf(
                tree_current_query, tree_num, tree_hyperplanes, tree_offsets,
                tree_children, rng_state,
            )
            if hints[HINT_ROWS]:
                for j in range(leaf_start, leaf_end):
                    advise_rows(data, tree_indices[tree_num, j], 1, page_size)
            for j in range(leaf_start, leaf_end):
                candidate = tree_indices[tree_num, j]
                if _visit(visited, candidate, marked):
                    d = np.float32(_distance(kernel, current_query, data[candidate], query_inv_norm))
                    simple_heap_push(heap_priorities, heap_indices, d, candidate)
                    if n_seeds == seed_d.shape[0]:
                        seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
                    n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                    n_initial_points += 1
    else:
        leaf_bounds = np.empty((tree_leaf_budget, 2), dtype=np.int32)
        leaf_count = _tree_spill_leaves(
            tree_current_query, rng_state, leaf_bounds, tree_hyperplanes,
            tree_offsets, tree_children, tree_leaf_budget, first_tree,
        )
        if hints[HINT_ROWS]:
            for leaf_num in range(leaf_count):
                for j in range(leaf_bounds[leaf_num, 0], leaf_bounds[leaf_num, 1]):
                    advise_rows(data, tree_indices[first_tree, j], 1, page_size)
        for leaf_num in range(leaf_count):
            for j in range(leaf_bounds[leaf_num, 0], leaf_bounds[leaf_num, 1]):
                candidate = tree_indices[first_tree, j]
                if _visit(visited, candidate, marked):
                    d = np.float32(_distance(kernel, current_query, data[candidate], query_inv_norm))
                    simple_heap_push(heap_priorities, heap_indices, d, candidate)
                    if n_seeds == seed_d.shape[0]:
                        seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
                    n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                    n_initial_points += 1

    # Random samples if needed
    n_random_samples = min(k, n_neighbors) - n_initial_points
    if n_random_samples > 0:
        for j in range(n_random_samples):
            candidate = np.int32(np.abs(tau_rand_int(rng_state)) % data.shape[0])
            if _visit(visited, candidate, marked):
                d = np.float32(_distance(kernel, current_query, data[candidate], query_inv_norm))
                simple_heap_push(heap_priorities, heap_indices, d, candidate)
                if n_seeds == seed_d.shape[0]:
                    seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
                n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)

    if n_seeds == 0:
        _clear_visited(visited, marked)
        return

    # Graph search
    distance_bound = _distance_bound(heap_priorities, heap_indices, epsilon, min_distance)
    d_vertex = seed_d[0]
    vertex = seed_i[0]
    n_seeds = _seed_pop(seed_d, seed_i, n_seeds)
    beam = max(np.int64(1), np.int64(hints[HINT_BEAM]))
    width = adjacency.shape[1]
    pending = np.empty(beam * width + 4, dtype=np.int32)
    pending_d = np.empty(4, dtype=np.float32)
    batch = np.empty(beam, dtype=np.int32)

    while d_vertex < distance_bound:
        if n_seeds + beam * width > seed_d.shape[0]:
            seed_d, seed_i = _grow_seeds(
                seed_d, seed_i, n_seeds, n_seeds + beam * width
            )
        # The vertices expanded together (see HINT_BEAM): this one, and the
        # next best still within the bound.
        batch[0] = vertex
        n_batch = 1
        while n_batch < beam and n_seeds > 0 and seed_d[0] < distance_bound:
            batch[n_batch] = seed_i[0]
            n_batch += 1
            n_seeds = _seed_pop(seed_d, seed_i, n_seeds)
        if adjacency_lines > 0 and n_seeds > 0:
            # The closest remaining candidate is likely expanded next: fetch its
            # neighbour list while this vertex is processed.
            if csr:
                _prefetch_neighbours(
                    adjacency, graph_indptr, graph_indices, seed_i[0], adjacency_lines
                )
            else:
                prefetch_row(adjacency, seed_i[0], adjacency_lines)
        if hints[HINT_GRAPH]:
            if n_seeds > 0:
                _advise_neighbours(
                    adjacency, graph_indptr, graph_indices, seed_i[0], page_size
                )
            for b in range(1, n_batch):
                _advise_neighbours(
                    adjacency, graph_indptr, graph_indices, batch[b], page_size
                )
        # Gather the unvisited neighbours first, prefetching their vectors, then
        # compare them four at a time. They are considered in their original
        # order, so the search path is unchanged.
        n_pending = 0
        for b in range(n_batch):
            # ``csr`` is a compile-time constant (0 or 1, see the search entry
            # points; not a bool, which numba's parfor lowering can confuse with a
            # literal 0 elsewhere in the kernel), so each layout gets its own loop:
            # indexing a padded row directly keeps in-memory searches as fast as
            # before CSR graphs were supported.
            if csr:
                for j in range(graph_indptr[batch[b]], graph_indptr[batch[b] + 1]):
                    candidate = graph_indices[j]
                    if candidate < 0:
                        break
                    if _visit(visited, candidate, marked):
                        pending[n_pending] = candidate
                        n_pending += 1
                        if prefetch_lines > 0:
                            prefetch_row(data, candidate, prefetch_lines)
                        if hints[HINT_ROWS]:
                            advise_rows(data, candidate, 1, page_size)
            else:
                row = adjacency[batch[b]]
                for j in range(row.shape[0]):
                    candidate = row[j]
                    if candidate < 0:
                        break
                    if _visit(visited, candidate, marked):
                        pending[n_pending] = candidate
                        n_pending += 1
                        if prefetch_lines > 0:
                            prefetch_row(data, candidate, prefetch_lines)
                        if hints[HINT_ROWS]:
                            advise_rows(data, candidate, 1, page_size)

        r = 0
        if kernel != KERNEL_PROXY_IP_QUERY:
            while r + 4 <= n_pending:
                four_distances_at(current_query, data, pending, r, pending_d, kernel)
                for s in range(4):
                    d = pending_d[s]
                    if d < distance_bound:
                        candidate = pending[r + s]
                        simple_heap_push(heap_priorities, heap_indices, d, candidate)
                        n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                        distance_bound = _distance_bound(
                            heap_priorities, heap_indices, epsilon, min_distance
                        )
                r += 4
        while r < n_pending:
            candidate = pending[r]
            d = np.float32(_distance(kernel, current_query, data[candidate], query_inv_norm))
            if d < distance_bound:
                simple_heap_push(heap_priorities, heap_indices, d, candidate)
                n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                distance_bound = _distance_bound(
                    heap_priorities, heap_indices, epsilon, min_distance
                )
            r += 1

        if n_seeds == 0:
            break
        d_vertex = seed_d[0]
        vertex = seed_i[0]
        n_seeds = _seed_pop(seed_d, seed_i, n_seeds)

    _clear_visited(visited, marked)



@numba.njit(inline="always")
def _prepare_queries(i, query_points, tree_query_points, query_is_normalized, normalize_query, tree_normalize_query):
    """Return (ok, current_query, tree_current_query) for query i."""
    if normalize_query and not query_is_normalized:
        norm = np.sqrt((query_points[i] ** 2).sum())
        if norm > 0.0:
            current_query = query_points[i] / norm
        else:
            return False, query_points[i], tree_query_points[i]
    else:
        current_query = query_points[i]
    if tree_normalize_query:
        # Zero queries have no defined angle; leave their row empty.
        tree_norm = np.sqrt((tree_query_points[i] ** 2).sum())
        if tree_norm == 0.0:
            return False, current_query, tree_query_points[i]
        if query_is_normalized:
            tree_current_query = tree_query_points[i]
        else:
            tree_current_query = tree_query_points[i] / tree_norm
    else:
        tree_current_query = tree_query_points[i]
    return True, current_query, tree_current_query


@numba.njit(inline="always", fastmath=True)
def _search_dense_serial(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state, kernel, csr,
):
    data = index.data
    adjacency = index.adjacency
    tree_hyperplanes = index.tree_hyperplanes
    tree_offsets = index.tree_offsets
    tree_children = index.tree_children
    tree_indices = index.tree_indices
    n_search_trees = index.n_search_trees
    tree_leaf_budget = index.tree_leaf_budget
    n_neighbors = index.n_neighbors
    min_distance = index.min_distance
    normalize_query = index.normalize_query
    tree_normalize_query = index.tree_normalize_query
    prefetch_lines = index.prefetch_lines
    adjacency_lines = index.adjacency_lines
    internal_rng_state = np.copy(rng_state)
    # Each search leaves ``visited`` clear (see _clear_visited).
    for i in range(query_points.shape[0]):
        heap_priorities = result[1][i]
        heap_indices = result[0][i]
        heap_priorities[:] = np.inf
        heap_indices[:] = -1
        ok, current_query, tree_current_query = _prepare_queries(
            i, query_points, tree_query_points, query_is_normalized,
            normalize_query, tree_normalize_query,
        )
        if not ok:
            continue
        _search_one(
            current_query, query_inv_norms[i], tree_current_query, heap_priorities,
            heap_indices, k,
            epsilon, visited, internal_rng_state, data, adjacency,
            index.graph_indptr, index.graph_indices, tree_hyperplanes, tree_offsets,
            tree_children, tree_indices,
            n_search_trees, tree_leaf_budget, n_neighbors, min_distance, kernel,
            prefetch_lines, adjacency_lines, index.route_centroids, index.route_bias,
            index.hints, index.page_size, csr,
        )
    return result


@numba.njit(fastmath=True, cache=True)
def search_dense_sqeuclidean(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_serial(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, KERNEL_SQEUCLIDEAN, 0,
    )


@numba.njit(fastmath=True, cache=True)
def search_dense_sqeuclidean_csr(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_serial(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, KERNEL_SQEUCLIDEAN, 1,
    )


@numba.njit(fastmath=True, cache=True)
def search_dense_alternative_dot(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_serial(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, KERNEL_ALT_DOT, 0,
    )


@numba.njit(fastmath=True, cache=True)
def search_dense_alternative_dot_csr(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_serial(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, KERNEL_ALT_DOT, 1,
    )


@numba.njit(fastmath=True, cache=True)
def search_dense_proxy_inner_product(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_serial(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, KERNEL_PROXY_IP_QUERY, 0,
    )


@numba.njit(fastmath=True, cache=True)
def search_dense_proxy_inner_product_csr(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_serial(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, KERNEL_PROXY_IP_QUERY, 1,
    )


@numba.njit(inline="always", fastmath=True)
def _search_dense_parallel(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state, csr,
):
    data = index.data
    adjacency = index.adjacency
    tree_hyperplanes = index.tree_hyperplanes
    tree_offsets = index.tree_offsets
    tree_children = index.tree_children
    tree_indices = index.tree_indices
    n_search_trees = index.n_search_trees
    tree_leaf_budget = index.tree_leaf_budget
    n_neighbors = index.n_neighbors
    min_distance = index.min_distance
    normalize_query = index.normalize_query
    tree_normalize_query = index.tree_normalize_query
    prefetch_lines = index.prefetch_lines
    adjacency_lines = index.adjacency_lines
    kernel = index.kernel
    # ``visited`` holds one visited set per thread, one after another (see
    # parallel_visited); the queries are split into as many contiguous chunks,
    # each searched with its own set, which its searches leave clear. (Asking
    # numba for the number of threads here would stop the function being
    # cached.)
    n_queries = query_points.shape[0]
    set_size = data.shape[0] // 8 + 1
    n_chunks = min(n_queries, max(1, visited.shape[0] // set_size))
    for chunk in numba.prange(n_chunks):
        visited_nodes = visited[chunk * set_size : (chunk + 1) * set_size]
        for i in range(chunk * n_queries // n_chunks, (chunk + 1) * n_queries // n_chunks):
            heap_priorities = result[1][i]
            heap_indices = result[0][i]
            heap_priorities[:] = np.inf
            heap_indices[:] = -1
            ok, current_query, tree_current_query = _prepare_queries(
                i, query_points, tree_query_points, query_is_normalized,
                normalize_query, tree_normalize_query,
            )
            if not ok:
                continue
            internal_rng_state = query_rng_state(rng_state, i)
            _search_one(
                current_query, query_inv_norms[i], tree_current_query, heap_priorities,
                heap_indices, k,
                epsilon, visited_nodes, internal_rng_state, data, adjacency,
                index.graph_indptr, index.graph_indices, tree_hyperplanes, tree_offsets,
                tree_children, tree_indices,
                n_search_trees, tree_leaf_budget, n_neighbors, min_distance, kernel,
                prefetch_lines, adjacency_lines, index.route_centroids, index.route_bias,
                index.hints, index.page_size, csr,
            )
    return result


@numba.njit(fastmath=True, cache=True, parallel=True)
def search_dense_parallel(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_parallel(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, 0,
    )


@numba.njit(fastmath=True, cache=True, parallel=True)
def search_dense_parallel_csr(
    index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
    visited, query_is_normalized, rng_state,
):
    return _search_dense_parallel(
        index, query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state, 1,
    )


@numba.njit(cache=True)
def _new_search_index(
    data, adjacency, graph_indptr, graph_indices, tree_hyperplanes, tree_offsets,
    tree_children, tree_indices, n_search_trees, tree_leaf_budget, n_neighbors, min_distance,
    normalize_query, tree_normalize_query, kernel, prefetch_lines,
    adjacency_lines, route_centroids, route_bias, hints, page_size,
):
    # Constructing the structref in a cached function avoids compiling its
    # constructor in every process.
    return SearchIndex(
        data, adjacency, graph_indptr, graph_indices, tree_hyperplanes, tree_offsets,
        tree_children, tree_indices, n_search_trees, tree_leaf_budget, n_neighbors, min_distance,
        normalize_query, tree_normalize_query, kernel, prefetch_lines,
        adjacency_lines, route_centroids, route_bias, hints, page_size,
    )


def parallel_visited(n_points, n_threads):
    """The visited sets a parallel batch search uses: one of ``n_points // 8 +
    1`` bytes per thread, in one array, all clear."""
    return np.zeros(max(1, int(n_threads)) * (n_points // 8 + 1), dtype=np.uint8)


def _readonly(array, dtype):
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


def stack_search_forest(search_forest, n_points):
    """Stack the search trees into (tree, ...) arrays, padding smaller trees.

    A tree may hold a subset of the points (a tree over a sample, or one tree of
    a routed forest); its row of indices is then padded with -1.
    """
    n_trees = len(search_forest)
    max_nodes = max(tree.children.shape[0] for tree in search_forest)
    max_points = max(tree.indices.shape[0] for tree in search_forest)
    dim = search_forest[0].hyperplanes.shape[1]
    hyperplanes = np.zeros((n_trees, max_nodes, dim), dtype=np.float32)
    offsets = np.zeros((n_trees, max_nodes), dtype=np.float32)
    children = np.full((n_trees, max_nodes, 2), -1, dtype=np.int32)
    indices = np.full((n_trees, max_points), -1, dtype=np.int32)
    for tree_num, tree in enumerate(search_forest):
        n_nodes = tree.children.shape[0]
        hyperplanes[tree_num, :n_nodes] = tree.hyperplanes
        offsets[tree_num, :n_nodes] = tree.offsets
        children[tree_num, :n_nodes] = tree.children
        indices[tree_num, : tree.indices.shape[0]] = tree.indices
    return hyperplanes, offsets, children, indices


@numba.njit(cache=True)
def _fill_padded_adjacency(indptr, indices, out):
    for i in range(out.shape[0]):
        start = indptr[i]
        degree = indptr[i + 1] - start
        for j in range(degree):
            out[i, j] = indices[start + j]
        for j in range(degree, out.shape[1]):
            out[i, j] = -1


def padded_adjacency(indptr, indices, alignment=64):
    """The CSR graph as fixed-width rows, -1 padded, each row starting on a cache line.

    Row ``v`` lives at a fixed offset, so the search can locate (and prefetch) a
    vertex's neighbours without first reading ``indptr[v]``.
    """
    n = indptr.shape[0] - 1
    per_line = alignment // 4
    max_degree = int(np.max(np.diff(indptr))) if n > 0 else 0
    slots = max(per_line, -(-max_degree // per_line) * per_line)
    buffer = np.empty(n * slots + per_line, dtype=np.int32)
    offset = (-buffer.ctypes.data % alignment) // 4
    adjacency = buffer[offset : offset + n * slots].reshape(n, slots)
    _fill_padded_adjacency(indptr, indices, adjacency)
    return adjacency


def default_adjacency_lines(adjacency):
    """Cache lines of the next vertex's adjacency row to prefetch (at most 2)."""
    return min(2, adjacency.shape[1] * adjacency.itemsize // 64)


GRAPH_LAYOUTS = ("padded", "csr")


def graph_arrays(indptr, indices, layout="padded", adjacency_lines=None):
    """The graph arrays of a search index: ``(adjacency, graph_indptr,
    graph_indices, adjacency_lines)``.

    ``"padded"`` copies the CSR graph into fixed-width, cache-line aligned rows
    (see :func:`padded_adjacency`), so a vertex's neighbours sit at a fixed
    offset. ``"csr"`` searches the CSR arrays themselves (int64 ``indptr``,
    int32 ``indices``; no copy if they already have those types, so they may be
    memory-mapped), with an empty ``(0, max_degree)`` adjacency. Padded rows
    are up to a few percent faster to search but, as most vertices have fewer
    neighbours than the widest, often several times larger.
    """
    if layout == "padded":
        adjacency = padded_adjacency(indptr, indices)
        if adjacency_lines is None:
            adjacency_lines = default_adjacency_lines(adjacency)
        return (
            adjacency,
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            adjacency_lines,
        )
    if layout != "csr":
        raise ValueError(f"graph layout must be one of {GRAPH_LAYOUTS}, got {layout!r}")
    graph_indptr = np.asarray(indptr)
    if graph_indptr.dtype != np.int64:
        graph_indptr = graph_indptr.astype(np.int64)
    graph_indices = np.asarray(indices)
    if graph_indices.dtype != np.int32:
        graph_indices = graph_indices.astype(np.int32)
    n = graph_indptr.shape[0] - 1
    max_degree = int(np.max(np.diff(graph_indptr))) if n > 0 else 0
    adjacency = np.empty((0, max(1, max_degree)), dtype=np.int32)
    if adjacency_lines is None:
        adjacency_lines = 1
    return adjacency, graph_indptr, graph_indices, adjacency_lines


def default_prefetch_lines(data):
    """Cache lines to prefetch per candidate vector.

    Whole rows up to 1KB; for longer rows only the first 8 lines (the hardware
    prefetcher follows the rest, and prefetching whole long rows measured 4-8%
    slower than this on 768- and 1024-dimensional float32 data).
    """
    lines = -(-data.shape[1] * data.itemsize // 64)
    return lines if lines <= 16 else 8


def route_arrays(route_centroids, route_bias, search_forest):
    """Checked routing arrays for a search index: empty (no routing) if None."""
    dim = search_forest[0].hyperplanes.shape[1]
    if route_centroids is None:
        return np.zeros((0, dim), dtype=np.float32), np.zeros(0, dtype=np.float32)
    route_centroids = np.asarray(route_centroids, dtype=np.float32)
    route_bias = np.asarray(route_bias, dtype=np.float32)
    if route_centroids.shape != (len(search_forest), dim) or route_bias.shape != (
        len(search_forest),
    ):
        raise ValueError("a routed forest needs one centroid and bias per tree")
    return route_centroids, route_bias


def make_cached_search_function(
    data, indptr, indices, search_forest, tree_leaf_budget, n_neighbors,
    min_distance, normalize_query, tree_normalize_query, kernel, parallel,
    prefetch_lines=None,
    adjacency_lines=None,
    route_centroids=None,
    route_bias=None,
    graph_layout="padded",
):
    """Bind an index's arrays to the cached search function.

    Returns a callable with the dense search closure's interface,
    ``search(query_points, tree_query_points, query_inv_norms, result, k,
    epsilon, visited, query_is_normalized, rng_state) -> result``. Its
    ``hints`` attribute (see ``HINT_ROWS``) switches read-ahead hints on and off.

    With ``route_centroids`` (one row per tree) and ``route_bias``, the forest
    is routed: a search starts from the tree of the centroid nearest the query
    (see ``_routed_trees``) instead of from every tree.

    ``graph_layout`` is how the search holds the graph (see :func:`graph_arrays`).
    """
    route_centroids, route_bias = route_arrays(
        route_centroids, route_bias, search_forest
    )
    # Padded and CSR graphs have separately compiled searches (see graph_arrays);
    # in-memory indexes use the padded ones, out-of-core global indexes CSR.
    csr = graph_layout == "csr"
    if parallel:
        dispatcher = search_dense_parallel_csr if csr else search_dense_parallel
    elif kernel == KERNEL_SQEUCLIDEAN:
        dispatcher = search_dense_sqeuclidean_csr if csr else search_dense_sqeuclidean
    elif kernel == KERNEL_PROXY_IP_QUERY:
        dispatcher = (
            search_dense_proxy_inner_product_csr if csr else search_dense_proxy_inner_product
        )
    else:
        dispatcher = search_dense_alternative_dot_csr if csr else search_dense_alternative_dot
    hyperplanes, offsets, children, tree_indices = stack_search_forest(
        search_forest, data.shape[0]
    )
    adjacency, graph_indptr, graph_indices, adjacency_lines = graph_arrays(
        indptr, indices, graph_layout, adjacency_lines
    )
    hints, page_size = default_hints()
    index = _new_search_index(
        _readonly(data, np.float32),
        _readonly(adjacency, np.int32),
        _readonly(graph_indptr, np.int64),
        _readonly(graph_indices, np.int32),
        _readonly(hyperplanes, np.float32),
        _readonly(offsets, np.float32),
        _readonly(children, np.int32),
        _readonly(tree_indices, np.int32),
        np.int64(len(search_forest)),
        np.int64(tree_leaf_budget),
        np.int64(n_neighbors),
        np.float32(min_distance),
        bool(normalize_query),
        bool(tree_normalize_query),
        np.int64(kernel),
        np.int64(default_prefetch_lines(data) if prefetch_lines is None else prefetch_lines),
        np.int64(adjacency_lines),
        _readonly(route_centroids, np.float32),
        _readonly(route_bias, np.float32),
        hints,
        page_size,
    )
    signature = (
        numba.typeof(index),  # index arrays and settings
        _array(types.float32, 2),  # query_points
        _array(types.float32, 2),  # tree_query_points
        _array(types.float32, 1),
        _HEAP_TYPE,  # result
        types.int64,  # k
        types.float32,  # epsilon
        _array(types.uint8, 1),  # visited
        types.boolean,  # query_is_normalized
        _array(types.int64, 1),  # rng_state
    )

    # Compile (or load from the on-disk cache) exactly this signature.
    entry_point = None
    try:
        dispatcher.compile(signature)
        entry_point = dispatcher.overloads[signature].entry_point
    except (AttributeError, KeyError, TypeError):
        entry_point = None

    if entry_point is not None:
        # Calling the entry point skips per-call type resolution, and a C-level
        # partial avoids a Python frame. The entry point only checks dtypes, so
        # callers must pass C-contiguous 2-D float32 queries and a result heap
        # from make_heap, as query() does; the visited set and rng state belong
        # to the index.
        search = functools.partial(entry_point, index)
        search.hints = hints
        return search

    float32 = np.float32

    def search(
        query_points, tree_query_points, query_inv_norms, result, k, epsilon,
        visited, query_is_normalized, rng_state,
    ):
        return dispatcher(
            index,
            np.ascontiguousarray(query_points, dtype=float32),
            np.ascontiguousarray(tree_query_points, dtype=float32),
            np.ascontiguousarray(query_inv_norms, dtype=float32),
            result, k, epsilon, visited, bool(query_is_normalized), rng_state,
        )

    search.hints = hints
    return search


# deheap_sort variants with on-disk caching (utils.deheap_sort is always
# parallel and not cached, so it would otherwise compile in every process).
@numba.njit(cache=True)
def deheap_sort_serial(indices, distances):
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1] - 1, 0, -1):
            indices[i, 0], indices[i, j] = indices[i, j], indices[i, 0]
            distances[i, 0], distances[i, j] = distances[i, j], distances[i, 0]
            siftdown(distances[i, :j], indices[i, :j], 0)
    return indices, distances


@numba.njit(parallel=True, cache=True)
def deheap_sort_parallel(indices, distances):
    for i in numba.prange(indices.shape[0]):
        for j in range(indices.shape[1] - 1, 0, -1):
            indices[i, 0], indices[i, j] = indices[i, j], indices[i, 0]
            distances[i, 0], distances[i, j] = distances[i, j], distances[i, 0]
            siftdown(distances[i, :j], indices[i, :j], 0)
    return indices, distances
