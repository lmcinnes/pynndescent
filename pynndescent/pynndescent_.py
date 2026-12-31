# Author: Leland McInnes <leland.mcinnes@gmail.com>
#
# License: BSD 2 clause

from contextlib import contextmanager
from warnings import catch_warnings, simplefilter, warn
import inspect
import numbers

import numba
import numpy as np
from sklearn.utils import check_random_state, check_array
from sklearn.preprocessing import normalize
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import (
    csr_array,
    isspmatrix_csr,
    vstack as sparse_vstack,
    issparse,
)
from scipy.sparse.csgraph import reverse_cuthill_mckee

import heapq

import pynndescent.sparse as sparse
import pynndescent.sparse_nndescent as sparse_nnd
import pynndescent.distances as pynnd_dist

from pynndescent.utils import (
    _check_count,
    finish_query_alternative_hellinger,
    finish_query_no_correction,
    finish_query_sqrt,
    finish_query_alternative_cosine,
    correct_sorted_sqrt,
    correct_sorted_alternative_cosine,
    correct_sorted_alternative_hellinger,
    l2_normalize_rows,
    l2_normalize_rows_into,
    rows_are_unit_norm,
    leaf_tree_ranges,
    hash_uniform,
    int32_bits_as_float32,
    float32_bits_as_int32,
    tau_rand_int,
    tau_rand,
    make_heap,
    deheap_sort,
    new_build_candidates,
    build_candidates_owner,
    candidate_order,
    ts,
    simple_heap_push,
    checked_flagged_heap_push,
    has_been_visited,
    mark_visited,
    check_and_mark_visited,
    generate_graph_update_array,
    apply_graph_update_array,
    sort_updates_by_block,
    apply_sorted_graph_update_array,
    initalize_heap_from_graph_indices,
    initalize_heap_from_graph_indices_and_distances,
    sparse_initalize_heap_from_graph_indices,
    EMPTY_GRAPH,
    CANDIDATE_CAP_MULTIPLIER,
)

from pynndescent.kernels import (
    KERNEL_ALT_DOT,
    KERNEL_MIPS,
    KERNEL_PROXY_IP_QUERY,
    KERNEL_SQEUCLIDEAN,
    select_kernel,
    generate_graph_update_array_batched,
    four_distances,
    _emit,
)
from pynndescent.hybrid_forest import make_hybrid_leaf_array
from pynndescent.leader_init import make_leader_leaves, resolve_tree_init
from pynndescent import leader_join
from pynndescent.progressive_build import (
    TREE_MULTIPLIER,
    TREE_PROJECTION_MIN_DIMENSION,
    leaf_order,
    progressive_build_applies,
    progressive_nn_descent,
    project_for_trees,
    sq8_build_codes,
    usable_build_codes,
)
from pynndescent.hub_tree import make_hub_search_tree
from pynndescent.search_graph import build_search_graph, permute_graph, permute_rows
from pynndescent.integer_dot import MAX_CODE_BYTES, TARGET_HAS_VNNI, aligned_padded_codes
from pynndescent.sq_encoding import adjust_sq4, query_moments, rotation_weights
from pynndescent.quantized_search import (
    SQ_MODES,
    encode as sq_encode,
    encode_rotated_sq4,
    encode_float16,
    fit_pca_projection,
    fit_scalar_quantizer,
    make_quantized_search_function,
    project_rows,
)
from pynndescent.query_sample import (
    merge_edge_rows,
    query_induced_edges,
    query_search_tree,
)
from pynndescent.search import (
    _distance_bound,
    make_cached_search_function,
    parallel_visited,
    deheap_sort_serial,
    deheap_sort_parallel,
)
from pynndescent.rp_trees import (
    make_forest,
    rptree_leaf_array,
    convert_tree_format,
    FlatTree,
    denumbaify_tree,
    renumbaify_tree,
    select_side,
    select_side_bit,
    sparse_select_side_ragged,
    sparse_hyperplanes_to_ragged,
    score_linked_tree,
)

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1

FLOAT32_EPS = np.finfo(np.float32).eps


@contextmanager
def _numba_threads(n_jobs):
    if n_jobs in (None, -1):
        yield
        return
    previous = numba.get_num_threads()
    numba.set_num_threads(n_jobs)
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _canonicalize_sparse_data(data):
    """Normalize CSR storage without changing the caller's arrays."""
    if not data.has_canonical_format or np.any(data.data == 0):
        data = data.copy()
        data.sum_duplicates()
        data.eliminate_zeros()
    return data


def is_c_contiguous(array_like):
    flags = getattr(array_like, "flags", None)
    return flags is not None and flags["C_CONTIGUOUS"]


_ALLOW_NAN_KWARG = (
    "ensure_all_finite"
    if "ensure_all_finite" in inspect.signature(check_array).parameters
    else "force_all_finite"
)


def _check_array(array, allow_nan=False, **kwargs):
    if allow_nan:
        kwargs[_ALLOW_NAN_KWARG] = "allow-nan"
    return check_array(array, **kwargs)


def _compute_nan_column_means(data):
    with catch_warnings():
        simplefilter("ignore", RuntimeWarning)
        col_means = np.nanmean(data, axis=0)
    return np.where(np.isnan(col_means), np.float32(0.0), col_means).astype(
        np.float32, copy=False
    )


def _nan_impute_with_means(data, col_means):
    if not np.isnan(data).any():
        return data
    imputed = data.copy()
    nan_rows, nan_cols = np.where(np.isnan(imputed))
    imputed[nan_rows, nan_cols] = col_means[nan_cols]
    return imputed


def _nan_impute_column_means(data):
    """Return a NaN-free copy with NaNs replaced by column means for trees."""
    if not np.isnan(data).any():
        return data
    return _nan_impute_with_means(data, _compute_nan_column_means(data))


def _default_transport_cost(dim):
    """Cost 1 between different bins, as in ``sparse.dummy_ground_metric``."""
    return 1.0 - np.eye(dim)


_METRIC_ARRAY_PARAMS = {
    "weighted_minkowski": (
        "w",
        1,
        "Weight vector",
        lambda dim: np.ones(dim, dtype=np.float32),
    ),
    "wminkowski": (
        "w",
        1,
        "Weight vector",
        lambda dim: np.ones(dim, dtype=np.float32),
    ),
    "standardised_euclidean": (
        "sigma",
        1,
        "Sigma vector",
        lambda dim: np.ones(dim, dtype=np.float32),
    ),
    "seuclidean": (
        "sigma",
        1,
        "Sigma vector",
        lambda dim: np.ones(dim, dtype=np.float32),
    ),
    "mahalanobis": (
        "vinv",
        2,
        "Inverse covariance matrix",
        lambda dim: np.eye(dim, dtype=np.float32),
    ),
    "kantorovich": ("cost", 2, "Cost matrix", _default_transport_cost),
    "wasserstein": ("cost", 2, "Cost matrix", _default_transport_cost),
    "sinkhorn": ("cost", 2, "Cost matrix", _default_transport_cost),
}


def _resolve_dist_args(func, metric_kwds, n_leading_args, default_kwds=None):
    """Resolve keyword arguments into positional trailing args."""
    kwds = dict(metric_kwds) if metric_kwds else {}
    if default_kwds:
        for key, value in default_kwds.items():
            kwds.setdefault(key, value)
    if not kwds:
        return ()

    sig = inspect.signature(func)
    if any(
        param.kind
        in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for param in sig.parameters.values()
    ):
        return tuple(kwds.values())

    bound = sig.bind(*([None] * n_leading_args), **kwds)
    bound.apply_defaults()
    return tuple(bound.args[n_leading_args:])


@numba.njit(parallel=True, cache=False, fastmath=True)
def generate_leaf_updates(
    updates, n_updates_per_thread, leaf_block, current_graph, data, dist, n_threads
):
    """Generate leaf updates into pre-allocated arrays for parallel efficiency."""
    n_leaves = leaf_block.shape[0]
    # Ceiling division: the buffers hold block_size / n_threads full leaves.
    leaves_per_thread = (n_leaves + n_threads - 1) // n_threads
    heap_distances = current_graph[1]

    # Reset update counts
    for t in range(n_threads):
        n_updates_per_thread[t] = 0

    for t in numba.prange(n_threads):
        start_leaf = t * leaves_per_thread
        end_leaf = min(start_leaf + leaves_per_thread, n_leaves)
        max_updates = updates.shape[1]
        count = 0

        for leaf_idx in range(start_leaf, end_leaf):
            for i in range(leaf_block.shape[1]):
                p = leaf_block[leaf_idx, i]
                if p < 0:
                    break

                for j in range(i + 1, leaf_block.shape[1]):
                    q = leaf_block[leaf_idx, j]
                    if q < 0:
                        break

                    d = dist(data[p], data[q])
                    # one-sided where only one heap can take it (see _emit)
                    if count < max_updates:
                        count = _emit(
                            updates, t, count, p, q, d, heap_distances[p, 0],
                            heap_distances,
                        )

        n_updates_per_thread[t] = count

    return updates


@numba.njit(
    locals={"d": numba.float32, "p": numba.int32, "q": numba.int32},
    cache=False,
    parallel=True,
    fastmath=True,
)
def init_rp_tree_direct(data, dist, current_graph, leaf_array, tree_ranges):
    """Leaf join writing straight into the heaps, one tree at a time.

    ``tree_ranges`` comes from :func:`pynndescent.utils.leaf_tree_ranges`:
    within a tree each point is in one leaf, so threads own whole leaves.
    Each heap gets the pushes of the bucketed path in the same order, and the
    ``d < threshold`` checks match the emit filter (which also skips NaNs).
    """
    indices = current_graph[0]
    priorities = current_graph[1]
    flags = current_graph[2]
    max_leaf_size = leaf_array.shape[1]
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            for i in range(max_leaf_size):
                p = leaf_array[leaf, i]
                if p < 0:
                    break
                for j in range(i + 1, max_leaf_size):
                    q = leaf_array[leaf, j]
                    if q < 0:
                        break
                    d = dist(data[p], data[q])
                    if d < priorities[p, 0]:
                        checked_flagged_heap_push(
                            priorities[p], indices[p], flags[p], d, q, np.uint8(1)
                        )
                    if d < priorities[q, 0]:
                        checked_flagged_heap_push(
                            priorities[q], indices[q], flags[q], d, p, np.uint8(1)
                        )


@numba.njit(
    locals={"d": numba.float32, "p": numba.int32, "q": numba.int32},
    cache=False,
    parallel=True,
    fastmath=True,
)
def init_rp_tree(data, dist, current_graph, leaf_array, n_threads=8):
    tree_ranges = leaf_tree_ranges(leaf_array, current_graph[0].shape[0])
    if tree_ranges.shape[0] > 0:
        init_rp_tree_direct(data, dist, current_graph, leaf_array, tree_ranges)
        return

    n_leaves = leaf_array.shape[0]
    block_size = n_threads * 64
    n_blocks = n_leaves // block_size

    max_leaf_size = leaf_array.shape[1]
    updates_per_thread = (
        int(block_size * max_leaf_size * (max_leaf_size - 1) / (2 * n_threads)) + 1
    )
    updates = np.zeros((n_threads, updates_per_thread, 3), dtype=np.float32)
    n_updates_per_thread = np.zeros(n_threads, dtype=np.int32)
    sorted_updates = np.empty((n_threads, 2 * updates_per_thread, 3), dtype=np.float32)
    block_offsets = np.zeros((n_threads, n_threads + 1), dtype=np.int64)

    n_vertices = current_graph[0].shape[0]

    for i in range(n_blocks + 1):
        block_start = i * block_size
        block_end = min(n_leaves, (i + 1) * block_size)

        leaf_block = leaf_array[block_start:block_end]

        generate_leaf_updates(
            updates,
            n_updates_per_thread,
            leaf_block,
            current_graph,
            data,
            dist,
            n_threads,
        )

        sort_updates_by_block(
            updates, n_updates_per_thread, sorted_updates, block_offsets, n_vertices, n_threads
        )
        apply_sorted_graph_update_array(
            current_graph, sorted_updates, block_offsets, n_threads
        )


@numba.njit(
    fastmath=True,
    locals={"d": numba.float32, "idx": numba.int32, "i": numba.int32},
    cache=False,
)
def init_random(n_neighbors, data, heap, dist, rng_state):
    if data.shape[0] < 2:
        return
    for i in range(data.shape[0]):
        if heap[0][i, 0] < 0.0:
            for j in range(n_neighbors - np.sum(heap[0][i] >= 0.0)):
                idx = np.abs(tau_rand_int(rng_state)) % data.shape[0]
                while idx == i:
                    idx = np.abs(tau_rand_int(rng_state)) % data.shape[0]
                d = dist(data[idx], data[i])
                checked_flagged_heap_push(
                    heap[1][i], heap[0][i], heap[2][i], d, idx, np.uint8(1)
                )

    return


@numba.njit(cache=True)
def init_from_neighbor_graph(heap, indices, distances):
    for p in range(indices.shape[0]):
        for k in range(indices.shape[1]):
            q = indices[p, k]
            d = distances[p, k]
            checked_flagged_heap_push(heap[1][p], heap[0][p], heap[2][p], d, q, 0)

    return


@numba.njit(cache=False)
def process_candidates(
    data,
    dist,
    current_graph,
    new_candidate_neighbors,
    old_candidate_neighbors,
    block_size,
    n_threads,
    update_array,
    n_updates_per_thread,
    sorted_updates,
    block_offsets,
    order,
    kernel=0,
):
    """Join pivot blocks, then apply their updates to the full graph.

    The batched kernels gather compact rows in the requested pivot order.
    Generic metrics continue to consume contiguous blocks of reservoirs.
    """
    c = 0
    n_vertices = new_candidate_neighbors.shape[0]
    n_pivots = n_vertices if kernel == 0 else len(order)
    for start in range(0, n_pivots, block_size):
        end = start + block_size
        if kernel != 0:
            generate_graph_update_array_batched(
                update_array,
                n_updates_per_thread,
                new_candidate_neighbors,
                old_candidate_neighbors,
                current_graph,
                data,
                kernel,
                n_threads,
                order[start:end],
            )
        else:
            new_candidate_block = new_candidate_neighbors[start:end]
            old_candidate_block = old_candidate_neighbors[start:end]
            generate_graph_update_array(
                update_array,
                n_updates_per_thread,
                new_candidate_block,
                old_candidate_block,
                current_graph,
                data,
                dist,
                n_threads,
            )

        if n_threads > 1:
            # Bucket updates by destination block so each thread only reads the
            # updates it will apply, instead of scanning every thread's updates.
            sort_updates_by_block(
                update_array,
                n_updates_per_thread,
                sorted_updates,
                block_offsets,
                n_vertices,
                n_threads,
            )
            c += apply_sorted_graph_update_array(
                current_graph, sorted_updates, block_offsets, n_threads
            )
        else:
            c += apply_graph_update_array(
                current_graph, update_array, n_updates_per_thread, n_threads
            )

    return c


@numba.njit()
def nn_descent_internal(
    current_graph,
    data,
    n_neighbors,
    rng_state,
    n_threads,
    max_candidates=50,
    dist=pynnd_dist.euclidean,
    n_iters=10,
    delta=0.001,
    verbose=False,
    kernel=0,
    propagation_width=0,
    leaf_array=None,
):
    n_vertices = data.shape[0]
    block_size = 16384
    leaves = np.empty(0, dtype=np.int64)
    if kernel != 0 and leaf_array is not None and leaf_array.shape[1] > 1:
        leaves = leaf_order(leaf_array, n_vertices)

    # Each worker joins at most block_size // n_threads + 1 rows.
    rows = min(block_size, n_vertices) // n_threads + 1
    max_updates_per_thread = rows * (max_candidates * (3 * max_candidates - 1) // 2)
    update_array = np.empty((n_threads, max_updates_per_thread, 3), dtype=np.float32)
    n_updates_per_thread = np.zeros(n_threads, dtype=np.int32)
    # Each update is written to at most two destination blocks.
    if n_threads > 1:
        sorted_updates = np.empty(
            (n_threads, 2 * max_updates_per_thread, 3), dtype=np.float32
        )
    else:
        sorted_updates = np.empty((1, 1, 3), dtype=np.float32)
    block_offsets = np.zeros((n_threads, n_threads + 1), dtype=np.int64)

    # Candidate workspace, reused across iterations; build_candidates_owner only
    # resets the rows it wrote on the previous iteration.
    new_candidate_indices = np.full((n_vertices, max_candidates), -1, dtype=np.int32)
    new_candidate_priority = np.full(
        (n_vertices, max_candidates), np.inf, dtype=np.float32
    )
    old_candidate_indices = np.full((n_vertices, max_candidates), -1, dtype=np.int32)
    old_candidate_priority = np.full(
        (n_vertices, max_candidates), np.inf, dtype=np.float32
    )
    active = np.ones(n_vertices, dtype=np.uint8)
    # Cross-block reverse edges, bucketed by owning thread (at most one per edge).
    degree = min(propagation_width or n_neighbors, n_neighbors)
    reverse_dst = np.empty(n_vertices * degree, dtype=np.int32)
    reverse_src = np.empty_like(reverse_dst)
    bucket_bounds = np.zeros((n_threads, n_threads + 1), dtype=np.int64)

    for n in range(n_iters):
        if verbose:
            print("\t", n + 1, " / ", n_iters)

        new_candidate_neighbors, old_candidate_neighbors = build_candidates_owner(
            current_graph,
            max_candidates,
            rng_state,
            n_threads,
            new_candidate_indices,
            new_candidate_priority,
            old_candidate_indices,
            old_candidate_priority,
            active,
            reverse_dst,
            reverse_src,
            bucket_bounds,
            CANDIDATE_CAP_MULTIPLIER * max_candidates,
            np.int64(n + 1) * np.int64(7919) + rng_state[0],
            propagation_width,
        )

        order = (
            candidate_order(active, leaves, n)
            if kernel != 0 else np.empty(0, dtype=np.int32)
        )
        c = process_candidates(
            data,
            dist,
            current_graph,
            new_candidate_neighbors,
            old_candidate_neighbors,
            block_size,
            n_threads,
            update_array,
            n_updates_per_thread,
            sorted_updates,
            block_offsets,
            order,
            kernel,
        )

        if c <= delta * n_neighbors * data.shape[0]:
            if verbose:
                print("\tStopping threshold met -- exiting after", n + 1, "iterations")
            return


@numba.njit()
def nn_descent(
    data,
    n_neighbors,
    rng_state,
    max_candidates=50,
    dist=pynnd_dist.euclidean,
    n_iters=10,
    delta=0.001,
    init_graph=EMPTY_GRAPH,
    rp_tree_init=True,
    leaf_array=None,
    low_memory=True,
    verbose=False,
    kernel=0,
    propagation_width=0,
):
    return nn_descent_with_threads(
        data, n_neighbors, rng_state, max_candidates, dist, n_iters, delta,
        init_graph, rp_tree_init, leaf_array, low_memory, verbose, kernel,
        numba.get_num_threads(), propagation_width,
    )


# numba.get_num_threads() inside a function keeps it out of the on-disk cache.
@numba.njit()
def nn_descent_with_threads(
    data, n_neighbors, rng_state, max_candidates, dist, n_iters, delta, init_graph,
    rp_tree_init, leaf_array, low_memory, verbose, kernel, n_threads, propagation_width=0,
):
    if init_graph[0].shape[0] == 1:  # EMPTY_GRAPH
        current_graph = make_heap(data.shape[0], n_neighbors)

        if rp_tree_init:
            init_rp_tree(data, dist, current_graph, leaf_array, n_threads=n_threads)

        init_random(n_neighbors, data, current_graph, dist, rng_state)
    elif (
        init_graph[0].shape[0] == data.shape[0]
        and init_graph[0].shape[1] == n_neighbors
    ):
        current_graph = init_graph
    else:
        raise ValueError("Invalid initial graph specified!")

    nn_descent_internal(
        current_graph,
        data,
        n_neighbors,
        rng_state,
        n_threads,
        max_candidates=max_candidates,
        dist=dist,
        n_iters=n_iters,
        delta=delta,
        verbose=verbose,
        kernel=kernel,
        propagation_width=propagation_width,
        leaf_array=leaf_array,
    )

    return deheap_sort(current_graph[0], current_graph[1])


# Same reason as diversify_squared_euclidean: a fixed distance lets numba cache it.
@numba.njit(cache=True)
def nn_descent_squared_euclidean(
    data, n_neighbors, rng_state, max_candidates, n_iters, delta, init_graph,
    rp_tree_init, leaf_array, low_memory, verbose, kernel, n_threads, propagation_width=0,
):
    return nn_descent_with_threads(
        data, n_neighbors, rng_state, max_candidates, pynnd_dist.squared_euclidean,
        n_iters, delta, init_graph, rp_tree_init, leaf_array, low_memory, verbose,
        kernel, n_threads, propagation_width,
    )


@numba.njit(cache=True)
def nn_descent_alternative_dot(
    data, n_neighbors, rng_state, max_candidates, n_iters, delta, init_graph,
    rp_tree_init, leaf_array, low_memory, verbose, kernel, n_threads, propagation_width=0,
):
    return nn_descent_with_threads(
        data, n_neighbors, rng_state, max_candidates, pynnd_dist.alternative_dot,
        n_iters, delta, init_graph, rp_tree_init, leaf_array, low_memory, verbose,
        kernel, n_threads, propagation_width,
    )


@numba.njit(cache=True)
def nn_descent_proxy_inner_product(
    data, n_neighbors, rng_state, max_candidates, n_iters, delta, init_graph,
    rp_tree_init, leaf_array, low_memory, verbose, kernel, n_threads, propagation_width=0,
):
    return nn_descent_with_threads(
        data, n_neighbors, rng_state, max_candidates, pynnd_dist.proxy_inner_product,
        n_iters, delta, init_graph, rp_tree_init, leaf_array, low_memory, verbose,
        kernel, n_threads, propagation_width,
    )


@numba.njit(cache=True)
def nn_descent_alternative_inner_product(
    data, n_neighbors, rng_state, max_candidates, n_iters, delta, init_graph,
    rp_tree_init, leaf_array, low_memory, verbose, kernel, n_threads, propagation_width=0,
):
    return nn_descent_with_threads(
        data, n_neighbors, rng_state, max_candidates,
        pynnd_dist.alternative_inner_product, n_iters, delta, init_graph,
        rp_tree_init, leaf_array, low_memory, verbose, kernel, n_threads, propagation_width,
    )


# Leaf size of the hub search tree when search_tree_leaf_size is None.
DEFAULT_SEARCH_TREE_LEAF_SIZE = 30


def run_nn_descent(
    data, n_neighbors, rng_state, max_candidates, dist, n_iters, delta, init_graph,
    rp_tree_init, leaf_array, low_memory, verbose, progressive="auto", codes=None,
    propagation_width=0, leaders=False,
):
    """NN-descent with the fastest available kernels.

    With ``progressive`` ("auto", True, "sq8" or False) and a fresh build from
    leaves on dense float32 squared euclidean / alternative dot data, the
    early phases run on 8-bit codes (see ``progressive_build``); "auto" does so
    from ``progressive_build.MIN_DIMENSION`` features up. Whatever the setting,
    the build stays on float32 if the codes are too coarse to order close
    neighbours (see ``progressive_build.usable_build_codes``).
    """
    kernel = select_kernel(dist, data)
    quantized = (
        progressive is not False
        and rp_tree_init
        and init_graph[0].shape[0] == 1
        and leaf_array is not None
        and leaf_array.shape[1] > 1
        and kernel in (KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT)
        and (
            (progressive in (True, "sq8") and data.shape[1] <= MAX_CODE_BYTES)
            or progressive_build_applies(kernel, data)
        )
    )
    if quantized:
        codes = usable_build_codes(data, leaf_array, n_neighbors, kernel, codes)
        if codes is None:
            if verbose:
                print(ts(), "8-bit codes are too coarse for this data, using float32")
            quantized = False
    if quantized or leaders:
        return progressive_nn_descent(
            data, n_neighbors, rng_state, max_candidates, kernel, n_iters, delta,
            leaf_array, numba.get_num_threads(), verbose=verbose, codes=codes,
            propagation_width=propagation_width, leaders=leaders, quantized=quantized,
        )
    if kernel == KERNEL_SQEUCLIDEAN:
        cached_nn_descent = nn_descent_squared_euclidean
    elif kernel == KERNEL_ALT_DOT:
        cached_nn_descent = nn_descent_alternative_dot
    elif dist is pynnd_dist.proxy_inner_product:
        cached_nn_descent = nn_descent_proxy_inner_product
    elif dist is pynnd_dist.alternative_inner_product:
        cached_nn_descent = nn_descent_alternative_inner_product
    else:
        return nn_descent(
            data, n_neighbors, rng_state, max_candidates, dist, n_iters, delta,
            init_graph, rp_tree_init, leaf_array, low_memory, verbose, kernel,
            propagation_width,
        )
    return cached_nn_descent(
        data, n_neighbors, rng_state, max_candidates, n_iters, delta, init_graph,
        rp_tree_init, leaf_array, low_memory, verbose, kernel, numba.get_num_threads(),
        propagation_width,
    )


@numba.njit(inline="always")
def _prune_edge(prune_probability, seed, i, j, m):
    if prune_probability >= 1.0:
        return True
    return hash_uniform(seed, i, j, m) < prune_probability


@numba.njit(parallel=True)
def diversify(
    indices, distances, data, dist, rng_state, prune_probability=1.0, relax=1.0
):
    """Relative-neighbourhood pruning of each row of a k-NN graph, in place.

    Each row is scanned in order of increasing distance; a candidate u is dropped
    if some already retained neighbour c (other than an exact duplicate of the
    row's point) is closer to u than the row's point is -- by a factor
    ``relax`` (``relax * dist(u, c) < dist(row, u)``, so ``relax > 1`` keeps
    more of the longer edges, as in alpha-pruning) -- with probability
    ``prune_probability`` per such c. Retained neighbours keep their order and
    the row is padded with (-1, inf).
    """
    n, k = indices.shape
    seed = rng_state[0]
    for i in numba.prange(n):
        # Retained neighbours are compacted into the front of the row
        n_retained = 1
        for j in range(1, k):
            u = indices[i, j]
            if u < 0:
                break
            d_iu = distances[i, j]
            keep = True
            for m in range(n_retained):
                if distances[i, m] > FLOAT32_EPS:
                    if relax * dist(data[u], data[indices[i, m]]) < d_iu:
                        if _prune_edge(prune_probability, seed, i, j, m):
                            keep = False
                            break
            if keep:
                indices[i, n_retained] = u
                distances[i, n_retained] = d_iu
                n_retained += 1
        for j in range(n_retained, k):
            indices[i, j] = -1
            distances[i, j] = np.inf

    return indices, distances


# Disk-cached diversify for the dense distances with cached builds. A
# function that takes the distance as an argument cannot be reused from the
# on-disk cache (its argument type differs between processes), so these fix the
# distance at compile time; other distances compile diversify per process.
@numba.njit(cache=True)
def diversify_squared_euclidean(
    indices, distances, data, rng_state, prune_probability, relax=1.0
):
    return diversify(
        indices, distances, data, pynnd_dist.squared_euclidean, rng_state,
        prune_probability, relax,
    )


@numba.njit(cache=True)
def diversify_alternative_dot(
    indices, distances, data, rng_state, prune_probability, relax=1.0
):
    return diversify(
        indices, distances, data, pynnd_dist.alternative_dot, rng_state,
        prune_probability, relax,
    )


@numba.njit(cache=True)
def diversify_proxy_inner_product(
    indices, distances, data, rng_state, prune_probability
):
    return diversify(
        indices, distances, data, pynnd_dist.proxy_inner_product, rng_state,
        prune_probability,
    )


@numba.njit(cache=True)
def diversify_alternative_inner_product(
    indices, distances, data, rng_state, prune_probability
):
    return diversify(
        indices, distances, data, pynnd_dist.alternative_inner_product, rng_state,
        prune_probability,
    )


@numba.njit()
def compute_degrees(indices):
    n = indices.shape[0]
    k = indices.shape[1]
    degree = np.zeros(n, dtype=np.int32)

    for i in range(n):
        for j in range(k):
            neighbor = indices[i, j]
            if neighbor >= 0:
                degree[i] += 1
                degree[neighbor] += 1

    return degree


@numba.njit()
def find_distance(indices, distances, source, target):
    k = indices.shape[1]
    for j in range(k):
        if indices[source, j] == target:
            return distances[source, j]
        if indices[source, j] < 0:
            break
    return np.float32(np.inf)


@numba.njit(parallel=True)
def diversify_degree_aware(
    indices, distances, data, dist, max_degree, aggressiveness=1.0, alpha=1.0
):
    """Diversify the k-NN graph with degree-aware pruning.

    This function applies relative neighborhood pruning with degree awareness.
    The aggressiveness parameter controls how much extra pruning is applied to
    edges involving high-degree nodes (hubs).

    Parameters
    ----------
    indices : ndarray of shape (n, k)
        The neighbor indices array (modified in place).
    distances : ndarray of shape (n, k)
        The neighbor distances array (modified in place).
    data : ndarray of shape (n, d)
        The original data points.
    dist : callable
        Distance function.
    max_degree : int
        Target maximum degree - nodes above this are candidates for adjusted pruning.
    aggressiveness : float (default=1.0)
        Controls the degree-aware pruning strength. Higher values prune more
        edges, particularly to/from high-degree hub nodes:
        - aggressiveness = 0: Standard diversify behavior (threshold = 1.0 for all)
        - aggressiveness = 1.0: Default, up to ~10% edge reduction vs standard
        - aggressiveness = 2.0: More aggressive, up to ~20% edge reduction
        - aggressiveness = 3.0: Very aggressive, up to ~25% edge reduction

        The threshold_factor for high-degree nodes scales as:
        1.0 + 0.04 * aggressiveness * min(degree_ratio - 1.0, 2.0)

        This means for a node at 2x max_degree with aggressiveness=1.0,
        we accept alternatives up to 4% longer than the direct edge.

    Returns
    -------
    indices : ndarray of shape (n, k)
        The pruned neighbor indices array.
    distances : ndarray of shape (n, k)
        The pruned neighbor distances array.
    """
    n = indices.shape[0]
    k = indices.shape[1]

    # Compute initial degrees (in undirected sense)
    degree = compute_degrees(indices)

    # Base rate of threshold adjustment per unit of excess degree ratio
    # At aggressiveness=1.0, this gives 4% max adjustment
    # Clamp to >= 0 since negative values have unintuitive behavior
    clamped_aggressiveness = max(np.float32(0.0), np.float32(aggressiveness))
    base_rate = np.float32(0.04) * clamped_aggressiveness

    for i in numba.prange(n):
        # Retained neighbours are compacted into the front of the row
        n_retained = 1
        for j in range(1, k):
            u = indices[i, j]
            if u < 0:
                break
            d_iu = distances[i, j]

            # Compute threshold factor based on target degree and aggressiveness
            # Higher degree targets get adjusted pruning based on aggressiveness
            tgt_degree_ratio = np.float32(degree[u]) / np.float32(max_degree)

            if tgt_degree_ratio > 1.0:
                # High degree node - adjust threshold based on aggressiveness
                excess_ratio = min(tgt_degree_ratio - 1.0, np.float32(2.0))
                threshold_factor = np.float32(1.0) + base_rate * excess_ratio
                # Clamp to reasonable range [0.8, 1.2] to avoid extreme behavior
                threshold_factor = max(
                    np.float32(0.8), min(np.float32(1.2), threshold_factor)
                )
            else:
                # Normal/low degree - standard threshold
                threshold_factor = np.float32(1.0)

            # Prune if there's an acceptable alternative path through any
            # retained neighbour
            keep = True
            for m in range(n_retained):
                if distances[i, m] > FLOAT32_EPS:
                    d_cu = dist(data[u], data[indices[i, m]])
                    if d_cu < d_iu * threshold_factor * alpha:
                        keep = False
                        break

            if keep:
                indices[i, n_retained] = u
                distances[i, n_retained] = d_iu
                n_retained += 1

        for j in range(n_retained, k):
            indices[i, j] = -1
            distances[i, j] = np.inf

    return indices, distances


@numba.njit()
def compute_degrees_csr(graph_indptr, graph_indices):
    """Compute the undirected degree of each node in a CSR graph.

    For the reverse graph (transpose of forward graph), this counts how many
    nodes point TO each node (in-degree in original graph).

    Parameters
    ----------
    graph_indptr: array of int
        CSR row pointer array
    graph_indices: array of int
        CSR column indices array

    Returns
    -------
    degrees: array of int
        The degree of each node
    """
    n_nodes = graph_indptr.shape[0] - 1
    degrees = np.zeros(n_nodes, dtype=np.int32)

    # Count outgoing edges for each node
    for i in range(n_nodes):
        degrees[i] += graph_indptr[i + 1] - graph_indptr[i]

    # Count incoming edges (edges where this node is a target)
    for i in range(graph_indptr[-1]):
        if graph_indices[i] < n_nodes:
            degrees[graph_indices[i]] += 1

    return degrees


def resort_tree_indices(tree, tree_order):
    """Given a new data indexing, resort the tree indices to match

    ``tree_order[old]`` is the new index of old point ``old``.
    """
    new_tree = FlatTree(
        tree.hyperplanes,
        tree.offsets,
        tree.children,
        np.asarray(tree_order)[tree.indices].astype(np.int32, order="C"),
        tree.leaf_size,
    )
    return new_tree


@numba.njit(cache=False, fastmath=True)
def rerank(nn_inds, queries, data, dist, n_neighbors, deheap_sort_function):
    heap = make_heap(queries.shape[0], n_neighbors)
    for i in range(queries.shape[0]):
        indices = heap[0][i]
        distances = heap[1][i]
        for j in range(nn_inds.shape[1]):
            idx = nn_inds[i, j]
            if idx < 0:
                continue
            d = dist(queries[i], data[idx])
            simple_heap_push(distances, indices, d, idx)

    result_nn_inds, result_nn_dists = deheap_sort_function(heap[0], heap[1])
    return result_nn_inds, result_nn_dists


def _quantize_int8_rows(data):
    """Encode dense rows with independent symmetric signed-int8 scales."""
    max_abs = np.max(np.abs(data), axis=1, keepdims=True)
    multipliers = np.divide(
        np.float32(127.0),
        max_abs,
        out=np.zeros_like(max_abs, dtype=np.float32),
        where=max_abs > 0.0,
    )
    scaled = data * multipliers
    np.rint(scaled, out=scaled)
    np.clip(scaled, -127.0, 127.0, out=scaled)
    return np.ascontiguousarray(scaled.astype(np.int8))


def _mips_augment(data, max_norm):
    """Append ``sqrt(max_norm**2 - |x|**2)`` to each row, so that all rows have
    norm ``max_norm`` and, for a query padded with a zero, euclidean order is
    inner-product order: ``|q' - x'|**2 = |q|**2 + max_norm**2 - 2 <q, x>``."""
    data = np.asarray(data, dtype=np.float32)
    squared_norms = np.einsum("ij,ij->i", data, data)
    if squared_norms.size and squared_norms.max() > np.float32(max_norm) ** 2 * (
        1.0 + 1e-5
    ):
        raise ValueError(
            "With metric='mips' new data may not have a larger norm than the "
            "data the index was built on; build a new index instead"
        )
    augmented = np.empty((data.shape[0], data.shape[1] + 1), dtype=np.float32)
    augmented[:, :-1] = data
    augmented[:, -1] = np.sqrt(
        np.maximum(np.float32(max_norm) ** 2 - squared_norms, 0.0)
    )
    return augmented


def _mips_pad_queries(query_data, n_features):
    """Pad queries with a zero feature for a ``metric='mips'`` index; returns
    the padded queries and their squared norms."""
    query_data = np.asarray(query_data, dtype=np.float32)
    if query_data.ndim != 2 or query_data.shape[1] != n_features:
        raise ValueError(
            "query_data must be a 2-D array with "
            f"{n_features} features, got shape {query_data.shape}"
        )
    padded = np.zeros((query_data.shape[0], n_features + 1), dtype=np.float32)
    padded[:, :-1] = query_data
    return padded, np.einsum("ij,ij->i", query_data, query_data)


def _int8_code_inv_norms(codes):
    """Return reciprocal L2 norms for rows of signed-int8 codes."""
    float_codes = codes.astype(np.float32)
    squared_norms = np.einsum("ij,ij->i", float_codes, float_codes)
    return np.divide(
        np.float32(1.0),
        np.sqrt(squared_norms),
        out=np.zeros(codes.shape[0], dtype=np.float32),
        where=squared_norms > 0.0,
    )


class NNDescent:
    """NNDescent for fast approximate nearest neighbor queries. NNDescent is
    very flexible and supports a wide variety of distances, including
    non-metric distances. NNDescent also scales well against high dimensional
    graph_data in many cases. This implementation provides a straightfoward
    interface, with access to some tuning parameters.

    Parameters
    ----------
    data: array of shape (n_samples, n_features)
        The training graph_data set to find nearest neighbors in.

    metric: string or callable (optional, default='euclidean')
        The metric to use for computing nearest neighbors. If a callable is
        used it must be a numba njit compiled function. Supported metrics
        include:

            * euclidean
            * nan_euclidean
            * manhattan
            * chebyshev
            * minkowski
            * canberra
            * braycurtis
            * mahalanobis
            * wminkowski
            * seuclidean
            * cosine
            * direct_cosine
            * dot
            * correlation
            * haversine
            * hamming
            * jaccard
            * dice
            * russelrao
            * kulsinski
            * rogerstanimoto
            * sokalmichener
            * sokalsneath
            * yule
            * hellinger
            * wasserstein-1d
            * mips

        Pass metric arguments by name through ``metric_kwds``. For a custom
        metric with variadic arguments, pass values in positional order.

        ``mips`` (maximum inner product search, dense data only) finds the
        points with the largest inner product with each query, without
        normalizing the data. The index appends ``sqrt(M**2 - |x|**2)``, where
        ``M`` is the largest norm in the data, to each point and queries are
        padded with a zero, so that euclidean distance on the augmented data
        orders points by inner product; the index is otherwise a euclidean
        one. Query distances are negative inner products. As the augmented
        distances share a large constant term, ``mips`` searches need much
        smaller ``epsilon`` values than other metrics for the same recall
        (typically 0.002 to 0.05 rather than the default 0.1, which can come
        close to an exhaustive search).

    metric_kwds: dict (optional, default {})
        Arguments to pass on to the metric, such as the ``p`` value for
        Minkowski distance.

    n_neighbors: int (optional, default=30)
        The number of neighbors to use in k-neighbor graph graph_data structure
        used for fast approximate nearest neighbor search. Larger values
        will result in more accurate search results at the cost of
        computation time.

    n_trees: int (optional, default=None)
        This implementation uses random projection forests for initializing the index
        build process. This parameter controls the number of trees in that forest. A
        larger number will result in more accurate neighbor computation at the cost
        of performance. The default of None means a value will be chosen based on the
        size of the data (typically 3-12 trees). Benchmarks show that 2-4 trees are
        usually sufficient for best recall.

    leaf_size: int (optional, default=None)
        The maximum number of points in a leaf for the random projection trees.
        The default of None means a value will be chosen based on n_neighbors
        (typically 60-200, computed as 5 * n_neighbors capped at 256). Benchmarks
        show that larger leaf sizes (100-200) often yield the best recall.

    pruning_degree_multiplier: float (optional, default=1.5)
        How aggressively to prune the graph. Since the search graph is undirected
        (and thus includes nearest neighbors and reverse nearest neighbors) vertices
        can have very high degree -- the graph will be pruned such that no
        vertex has degree greater than
        ``pruning_degree_multiplier * n_neighbors``.

    diversify_prob: float (optional, default=1.0)
        The search graph get "diversified" by removing potentially unnecessary
        edges. This controls the volume of edges removed. A value of 0.0 ensures
        that no edges get removed, and larger values result in significantly more
        aggressive edge removal. A value of 1.0 will prune all edges that it can.

    diversify_method: string (optional, default="standard")
        How the search graph is diversified. ``"standard"`` removes an edge
        from a point to a neighbor whenever a closer, already retained neighbor
        is nearer to that neighbor than the point is. ``"degree_aware"`` also
        prunes edges to high-degree "hub" vertices more readily (see
        ``degree_prune_aggressiveness``), giving a sparser search graph.

    degree_prune_aggressiveness: float (optional, default=1.0)
        Only used with ``diversify_method="degree_aware"``. Controls how much
        more readily edges to high-degree vertices are pruned; 0.0 is equivalent
        to standard diversification, and larger values prune more (1.0 removes
        up to about 10% more edges than standard diversification, 3.0 up to
        about 25%).

    diversify_alpha: float (optional, default=1.0)
        Relaxation of the standard diversification for dense euclidean, cosine
        and dot data: an edge to a neighbor is only pruned when a retained
        neighbor is closer to it by a factor of ``diversify_alpha`` (as in
        alpha-pruning). Values above 1.0 keep more long edges, giving a denser
        but easier to navigate search graph.

    n_search_trees: int (optional, default=None)
        No longer has any effect; a single search tree is always used.

        .. deprecated:: 0.5.5
            This parameter will be removed in the next version.

    search_tree_leaf_size: int (optional, default=None)
        The maximum number of points in a leaf for the search tree (hub tree).
        This is independent of leaf_size which controls the init RP trees.
        The default of None means a value will be chosen automatically (currently 30).
        Smaller values may improve search accuracy at the cost of more tree traversals.

    max_search_tree_depth: int (optional, default=None)
        Maximum depth of the search tree. If None, uses max_rptree_depth.
        This allows independent tuning of search tree depth vs init tree depth.

    quantization: string or None (optional, default=None)
        Store a compressed copy of the data and search with it, then rerank the
        best candidates with the exact distance (see ``query``). Options are:

            * ``"binary"``: one bit per feature (sign); euclidean, l2, cosine,
              dot, hamming and jaccard metrics.
            * ``"uint8"`` / ``"uint4"``: per-feature quantile codes; euclidean,
              l2, cosine and dot metrics.
            * ``"int8"``: symmetric signed 8-bit codes with a per-row scale;
              cosine, direct_cosine and dot metrics on dense data.
            * ``"sq8"`` / ``"sq4"``: per-feature affine codes of 8 or 4 bits
              (two 4-bit codes per byte), searched with the float32 query
              against the codes, with the best candidates reranked exactly in
              the same compiled call for dense Euclidean, cosine, dot and
              maximum inner product searches.
            * ``"sq4_rotated"`` applies a seeded, signed Hadamard transform to
              SQ4 search codes for dense Euclidean, cosine and dot data. Trees
              and reranking use the original coordinates. Incompatible with
              ``quantization_dims``.

        Quantization is applied when the index is prepared. The full precision
        data is kept for reranking, so it does not reduce memory use.

    rerank_precision: string (optional, default="float32")
        With SQ8, SQ4 or rotated SQ4, the precision of the data the
        best candidates are reranked with. ``"float16"`` keeps an extra half
        precision copy (2 bytes per feature) and reranks from it: half the
        memory traffic for the reranking step, which dominates its cost, with
        distances accurate to about three significant digits.

    quantization_dims: int, float or None (optional, default=None)
        With ``"sq8"`` or ``"sq4"`` quantization, search over codes of the data
        projected onto its top principal components rather than over every
        feature; candidates are still reranked with all features. An integer
        is the number of components; a float in (0, 1) keeps the fewest
        components that explain that fraction of the variance. Shorter codes
        make each search step cheaper, at the cost of a less exact search
        distance (so a larger ``candidate_width`` may be needed) and of
        projecting each query. This pays off for high dimensional data whose
        variance is concentrated in fewer directions (such as many text
        embeddings); if more than two thirds of the features would be kept no
        projection is used. None (the default) searches every feature.

    tree_init: "auto", "leaders", True or False (optional, default="auto")
        Use overlapping leaders for dense cosine or dot data, random projection
        trees (True), or random initialization (False). "auto" chooses leaders
        for at least one million rows on those metrics with default tree
        settings. Otherwise it selects random projection trees. Leaders use
        two levels of overlapping spherical partitions, independent of the
        search tree. This can reduce build time at some cost in recall.
        Supplying an initial graph or setting n_trees=0 disables both
        partitioning methods.

    init_graph: np.ndarray (optional, default=None)
        2D array of indices of candidate neighbours of the shape
        (data.shape[0], n_neighbours). If the j-th neighbour of the i-th
        instances is unknown, use init_graph[i, j] = -1

    init_dist: np.ndarray (optional, default=None)
        2D array with the same shape as init_graph,
        such that metric(data[i], data[init_graph[i, j]]) equals
        init_dist[i, j]

    random_state: int, RandomState instance or None, optional (default: None)
        If int, random_state is the seed used by the random number generator;
        If RandomState instance, random_state is the random number generator;
        If None, the random number generator is the RandomState instance used
        by `np.random`.

    low_memory: boolean (optional, default=True)
        Whether to use a lower memory, but more computationally expensive
        approach to index construction.

    propagation_width: int (optional, default=None)
        Number of outgoing neighbours per point used to build candidate
        lists on dense data. A smaller width than n_neighbors keeps the
        full result heap but only its closest entries can propose forward
        or reverse candidates. A larger width retains extra neighbours
        during construction, then discards them after sorting. Both can
        change build time and recall. None uses n_neighbors. Progressive
        builds retain their extra SQ8 headroom before exact rescoring.

    max_candidates: int (optional, default=None)
        Limit on each of the new and old candidate lists after combining
        forward and reverse neighbours. Defaults to the smaller of 60 and
        the propagation width. Leader builds round widths 30 and 31 up to
        32 slots, retaining the original occurrence cap. Set max_candidates
        explicitly to hold the list capacity fixed.

    max_rptree_depth: int (optional, default=200)
        Maximum depth of random projection trees used for initializing NN-descent.
        Increasing this may result in a richer, deeper random projection forest,
        but it may be composed of many degenerate branches. Increase leaf_size
        in order to keep shallower, wider nondegenerate trees. Such wide trees,
        however, may yield poor performance of the preparation of the NN descent.

    n_iters: int (optional, default=None)
        The maximum number of NN-descent iterations to perform. The
        NN-descent algorithm can abort early if limited progress is being
        made, so this only controls the worst case. Don't tweak
        this value unless you know what you're doing. The default of None means
        a value will be chosen based on the size of the graph_data.

    delta: float (optional, default=0.001)
        Controls the early abort due to limited progress. Larger values
        will result in earlier aborts, providing less accurate indexes,
        and less accurate searching. Don't tweak this value unless you know
        what you're doing.

    n_jobs: int or None, optional (default=None)
        The number of threads to use for index construction and preparation.
        ``None`` or ``-1`` use numba's current number of threads (all cores
        unless changed with ``numba.set_num_threads`` or the
        ``NUMBA_NUM_THREADS`` environment variable).

    compressed: bool (optional, default=False)
        Whether to prune out data not needed for searching the index. This will
        result in a significantly smaller index, particularly useful for saving,
        but will remove information that might otherwise be useful.

    progressive_build: "auto", True, "sq8" or False (optional, default="auto")
        Whether to build the graph progressively. The initial leaf join and the
        first NN-descent iterations run on 8-bit scalar-quantized codes (scored
        with integer dot products, several times faster than float32 on wide
        data) with somewhat wider neighbour lists, which are then re-scored
        exactly and refined with float32 NN-descent. The final graph has exact
        distances and typically equal or better recall. It applies to dense
        float32 data with euclidean, cosine or dot metrics and tree
        initialisation; "auto" uses it from 512 features up, where it is
        faster (around 25% at 784 features, 45% at 4096). It needs about half
        the data's memory again during the build. The initialisation forest
        then decides its splits on the same codes (see ``tree_codes``); with
        ``tree_codes=False``, from 1024 features up it is instead built on a
        128-dimensional random projection of the data, with 1.5 times as many
        trees. ``True`` and ``"sq8"`` enable progressive construction even for
        shorter vectors. ``False`` keeps the original build throughout. With any
        setting, the build runs on float32 throughout if a sample of the data
        shows that the codes are too coarse to order close neighbours (points in
        clusters that are tiny compared with the spread of the data).

    tree_codes: "auto", True or False (optional, default="auto")
        Whether to decide the sides of the initialisation forest's splits on
        8-bit scalar-quantized (SQ8) codes of the data. Splits are still chosen
        on the float32 data, but every point's side is computed with an integer
        dot product, reading a quarter of the bytes. It applies to dense
        float32 data with euclidean, cosine or dot metrics; "auto" uses it
        whenever the build is progressive (see ``progressive_build``), which
        reuses the same codes, so encoding costs nothing extra. When used, the
        forest is built on the full-dimensional codes rather than a random
        projection.

    parallel_batch_queries: bool (optional, default=False)
        Whether to use parallelism of batched queries. This can be useful for large
        batches of queries on multicore machines, but results in performance degradation
        for single queries, so is poor for streaming use.

    verbose: bool (optional, default=False)
        Whether to print status graph_data during the computation.

    bit_metric: bool (optional, default=False)
        Whether ``metric`` assumes bit-packed data. Only to be used if ``metric`` is
        a callable; if ``metric`` is a string referring to one of the available already
        implemented metrics, this argument is ignored.

    angular_trees: bool (optional, default=False)
        Whether angular trees should be used in initialization. Only to be used if
        ``metric`` is a callable; if ``metric`` is a string referring to one of the
        available already implemented metrics, this argument is ignored.

    search_tree_leaf_budget: int (optional, default=1)
        Number of dense search-tree leaves used to initialize each query. A value
        of 1 preserves hard routing. Larger values enable best-first spill routing
        through alternate branches ranked by their hyperplane margin.
    """

    def __init__(
        self,
        data,
        metric="euclidean",
        metric_kwds=None,
        n_neighbors=30,
        n_trees=None,
        leaf_size=None,
        pruning_degree_multiplier=1.5,
        diversify_prob=1.0,
        diversify_method="standard",
        degree_prune_aggressiveness=1.0,
        diversify_alpha=1.0,
        n_search_trees=None,
        search_tree_leaf_size=None,
        max_search_tree_depth=None,
        quantization=None,
        tree_init="auto",
        init_graph=None,
        init_dist=None,
        random_state=None,
        low_memory=True,
        max_candidates=None,
        max_rptree_depth=200,
        n_iters=None,
        delta=0.001,
        n_jobs=None,
        compressed=False,
        parallel_batch_queries=False,
        verbose=False,
        bit_metric=False,
        angular_trees=False,
        search_tree_leaf_budget=1,
        rerank_precision="float32",
        quantization_dims=None,
        progressive_build="auto",
        tree_codes="auto",
        propagation_width=None,
    ):

        n_neighbors = _check_count("n_neighbors", n_neighbors)
        if max_candidates is not None:
            max_candidates = _check_count("max_candidates", max_candidates)
        if leaf_size is not None:
            leaf_size = _check_count("leaf_size", leaf_size)
        if search_tree_leaf_size is not None:
            search_tree_leaf_size = _check_count("search_tree_leaf_size", search_tree_leaf_size)

        # Decided on the input as given, before check_array may copy or convert it.
        if getattr(data, "dtype", None) == np.float32 and (
            issparse(data) or is_c_contiguous(data)
        ):
            copy_on_normalize = True
        else:
            copy_on_normalize = False

        # Validate the input before anything below reads data.shape, so that
        # invalid input raises check_array's ValueError instead of an unrelated error.
        if metric in ("bit_hamming", "bit_jaccard") or (
            callable(metric) and bit_metric
        ):
            data = check_array(data, dtype=np.uint8, order="C")
            self._input_dtype = np.uint8
        else:
            data = _check_array(
                data,
                allow_nan=(metric == "nan_euclidean"),
                dtype=np.float32,
                accept_sparse="csr",
                order="C",
            )
            self._input_dtype = np.float32
        if metric == "nan_euclidean" and issparse(data):
            raise ValueError(
                "metric='nan_euclidean' is only supported for dense data"
            )

        if init_graph is not None:
            init_graph = np.asarray(init_graph)
            if init_graph.ndim != 2 or init_graph.shape[0] != data.shape[0]:
                raise ValueError("Init graph size does not match dataset size!")
            if not np.issubdtype(init_graph.dtype, np.integer):
                raise ValueError("init_graph must contain integer indices")
            if init_graph.size and (
                init_graph.min() < -1 or init_graph.max() >= data.shape[0]
            ):
                raise ValueError("init_graph indices must be -1 or valid data row indices")
            if init_dist is not None:
                init_dist = np.asarray(init_dist)
                if init_graph.shape != init_dist.shape:
                    raise ValueError(
                        "The shapes of init graph and init distances do not match!"
                    )

        if propagation_width is not None:
            if (
                isinstance(propagation_width, (bool, np.bool_))
                or not isinstance(propagation_width, (int, np.integer))
                or propagation_width < 1
                or propagation_width >= data.shape[0]
            ):
                raise ValueError("propagation_width must be a positive integer below n_samples")
            if issparse(data):
                raise ValueError("propagation_width is only supported for dense data")
        self.propagation_width = propagation_width

        self.tree_init = resolve_tree_init(
            tree_init, data, metric, n_trees, leaf_size, max_rptree_depth,
            tree_codes, init_graph, issparse(data),
        )
        if n_trees is None:
            n_trees = max(3, min(12, int(round(2.0 * np.log10(data.shape[0])))))
        if n_iters is None:
            n_iters = max(5, int(round(np.log2(data.shape[0]))))

        self.n_trees = n_trees
        self.angular_trees = angular_trees
        self.n_trees_after_update = max(2, int(np.round(self.n_trees / 3)))
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.metric_kwds = metric_kwds
        self.bit_metric = bit_metric
        self.leaf_size = leaf_size
        self.prune_degree_multiplier = pruning_degree_multiplier
        self.diversify_prob = diversify_prob
        self.diversify_method = diversify_method
        self.degree_prune_aggressiveness = degree_prune_aggressiveness
        if diversify_alpha < 1.0:
            raise ValueError("diversify_alpha must be at least 1")
        self.diversify_alpha = diversify_alpha
        if n_search_trees is not None:
            warn(
                "n_search_trees no longer has any effect and will be removed in "
                "the next version.",
                FutureWarning,
            )
        self.n_search_trees = n_search_trees
        self.search_tree_leaf_size = search_tree_leaf_size
        if search_tree_leaf_budget < 1:
            raise ValueError("search_tree_leaf_budget must be at least 1")
        self.search_tree_leaf_budget = search_tree_leaf_budget
        self.max_search_tree_depth = max_search_tree_depth
        self.max_rptree_depth = max_rptree_depth
        self.max_candidates = max_candidates
        self.quantization = quantization
        if quantization == "sq4_rotated" and (
            metric not in ("euclidean", "l2", "sqeuclidean", "cosine", "dot")
            or quantization_dims is not None
            or issparse(data)
        ):
            raise ValueError(
                "sq4_rotated requires dense euclidean, cosine or dot data without quantization_dims"
            )
        if rerank_precision not in ("float32", "float16"):
            raise ValueError(
                f"rerank_precision must be 'float32' or 'float16', got {rerank_precision!r}"
            )
        if rerank_precision == "float16" and quantization not in SQ_MODES:
            raise ValueError("rerank_precision='float16' requires sq8 or sq4 quantization (including sq4_rotated)")
        self.rerank_precision = rerank_precision
        if quantization_dims is not None:
            if quantization not in SQ_MODES:
                raise ValueError("quantization_dims requires sq8 or sq4 quantization")
            if isinstance(quantization_dims, (bool, np.bool_)) or not (
                (isinstance(quantization_dims, numbers.Integral) and quantization_dims >= 1)
                or (
                    isinstance(quantization_dims, numbers.Real)
                    and not isinstance(quantization_dims, numbers.Integral)
                    and 0.0 < quantization_dims < 1.0
                )
            ):
                raise ValueError(
                    "quantization_dims must be a positive integer or a fraction of "
                    f"variance in (0, 1), got {quantization_dims!r}"
                )
        self.quantization_dims = quantization_dims
        if progressive_build not in ("auto", True, "sq8", False):
            raise ValueError(
                f"progressive_build must be 'auto', True, 'sq8' or False, got {progressive_build!r}"
            )
        self.progressive_build = progressive_build
        if tree_codes not in ("auto", True, False):
            raise ValueError(
                f"tree_codes must be 'auto', True or False, got {tree_codes!r}"
            )
        self.tree_codes = tree_codes
        self.low_memory = low_memory
        self.n_iters = n_iters
        self.delta = delta
        self.dim = data.shape[1]
        self.n_jobs = n_jobs
        self.compressed = compressed
        self.parallel_batch_queries = parallel_batch_queries
        self.verbose = verbose

        if issparse(data):
            data = _canonicalize_sparse_data(data)

        self._raw_data = data

        self.random_state = random_state

        current_random_state = check_random_state(self.random_state)

        self._distance_correction = None

        # Dense cosine is computed as a dot product on unit-normalized data, which
        # lets it share the fast dot-product kernels.
        self._normalized_data = metric in ("dot", "direct_cosine") or (
            metric == "cosine" and not issparse(data)
        )

        self._is_proxy_distance = False
        self._is_sparse = isspmatrix_csr(data) or isinstance(data, csr_array)
        if not self._is_sparse:
            self._set_distance_func()

        if metric in (
            "cosine",
            "direct_cosine",
            "dot",
            "correlation",
            "dice",
            "jaccard",
            "hellinger",
            "hamming",
            "bit_hamming",
            "bit_jaccard",
        ):
            self._angular_trees = True
            if metric in ("bit_hamming", "bit_jaccard"):
                self._bit_trees = True
            else:
                self._bit_trees = False
        else:
            if callable(self.metric) and self.angular_trees:
                self._angular_trees = True
            else:
                self._angular_trees = False
            if callable(self.metric) and self.bit_metric:
                self._bit_trees = True
            else:
                self._bit_trees = False

        if self._normalized_data:
            if issparse(data):
                data = normalize(data, norm="l2", copy=copy_on_normalize)
            elif not rows_are_unit_norm(data):
                # Parallel; sklearn's normalize is single threaded (4s vs 0.2s
                # for 8GB). Already unit-norm data skips this, and the copy.
                out = np.empty_like(data) if copy_on_normalize else data
                data = l2_normalize_rows_into(data, out)
            self._raw_data = data

        self._mips_max_norm = None
        if metric == "mips":
            if issparse(data):
                raise ValueError("metric='mips' is only supported for dense data")
            max_norm = np.sqrt(np.einsum("ij,ij->i", data, data).max(initial=0.0))
            self._mips_max_norm = np.float32(max_norm)
            data = _mips_augment(data, self._mips_max_norm)
            self._raw_data = data

        self.rng_state = current_random_state.randint(INT32_MIN, INT32_MAX, 3).astype(
            np.int64
        )
        self.search_rng_state = current_random_state.randint(
            INT32_MIN, INT32_MAX, 3
        ).astype(np.int64)
        # Warm up the rng state
        for i in range(10):
            _ = tau_rand_int(self.search_rng_state)

        with _numba_threads(self.n_jobs):
            self._build_neighbor_graph(init_graph, init_dist, current_random_state)

    def _build_neighbor_graph(self, init_graph, init_dist, current_random_state):
        data = self._raw_data
        n_trees, n_iters, verbose = self.n_trees, self.n_iters, self.verbose
        if self.tree_init:
            if verbose:
                if self.tree_init == "leaders":
                    print(ts(), "Building overlapping leader partitions")
                else:
                    print(ts(), "Building RP forest with", str(n_trees), "trees")
            leaf_array = self._build_init_forest(
                data, n_trees, self.rng_state, current_random_state
            )
        else:
            self._rp_forest = None
            leaf_array = np.array([[-1]])

        if isspmatrix_csr(self._raw_data) or isinstance(self._raw_data, csr_array):

            self._is_sparse = True
            effective_max_candidates = self.max_candidates
            if effective_max_candidates is None:
                effective_max_candidates = min(60, self.n_neighbors)

            if not self._raw_data.has_sorted_indices:
                self._raw_data.sort_indices()

            self._set_sparse_distance_func()

            if init_graph is None:
                _init_graph = EMPTY_GRAPH
            else:
                _init_graph = make_heap(init_graph.shape[0], self.n_neighbors)
                _init_graph = sparse_initalize_heap_from_graph_indices(
                    _init_graph,
                    init_graph,
                    self._raw_data.indptr,
                    self._raw_data.indices,
                    self._raw_data.data,
                    self._distance_func,
                )

            if verbose:
                print(ts(), "metric NN descent for", str(n_iters), "iterations")

            self._neighbor_graph = sparse_nnd.nn_descent(
                self._raw_data.indices,
                self._raw_data.indptr,
                self._raw_data.data,
                self.n_neighbors,
                self.rng_state,
                max_candidates=effective_max_candidates,
                dist=self._distance_func,
                n_iters=self.n_iters,
                delta=self.delta,
                rp_tree_init=True,
                leaf_array=leaf_array,
                init_graph=_init_graph,
                low_memory=self.low_memory,
                verbose=verbose,
            )

        else:

            self._is_sparse = False

            if init_graph is None:
                _init_graph = EMPTY_GRAPH
            else:
                _init_graph = make_heap(init_graph.shape[0], self._build_width)
                if init_dist is None:
                    _init_graph = initalize_heap_from_graph_indices(
                        _init_graph, init_graph, data, self._distance_func
                    )
                else:
                    _init_graph = initalize_heap_from_graph_indices_and_distances(
                        _init_graph, init_graph, init_dist
                    )

            if verbose:
                print(ts(), "NN descent for", str(n_iters), "iterations")

            self._neighbor_graph = self._build_dense_graph(_init_graph, leaf_array, True)
            if hasattr(self, "_tree_codes"):
                del self._tree_codes

        if np.any(self._neighbor_graph[0][:, :-1] < 0):
            warn(
                "Failed to correctly find n_neighbors for some samples."
                " Results may be less than ideal. Try re-running with"
                " different parameters."
            )

    @property
    def _build_width(self):
        return max(self.n_neighbors, int(self.propagation_width or 0))

    def _build_dense_graph(self, init_graph, leaf_array, rp_tree_init):
        width = self._build_width
        limit = int(self.propagation_width or self.n_neighbors)
        max_candidates = self.max_candidates
        leaders = self.tree_init == "leaders" and rp_tree_init
        if max_candidates is None:
            max_candidates = min(60, limit)
            if leaders and 30 <= limit <= 32:
                # Use the entire 128-byte row. The occurrence cap still
                # follows the requested propagation width.
                max_candidates = 32
        graph = run_nn_descent(
            self._raw_data,
            width,
            self.rng_state,
            max_candidates,
            self._distance_func,
            self.n_iters,
            self.delta,
            low_memory=self.low_memory,
            rp_tree_init=rp_tree_init,
            init_graph=init_graph,
            leaf_array=leaf_array,
            verbose=self.verbose,
            progressive=self.progressive_build,
            codes=getattr(self, "_tree_codes", None),
            propagation_width=limit if limit < width else 0,
            leaders=leaders,
        )
        if width == self.n_neighbors:
            return graph
        # Release the wider buffers before preparing the search graph.
        return tuple(a[:, : self.n_neighbors].copy() for a in graph)

    def _build_init_forest(self, data, n_trees, rng_state, random_state):
        """Build the selected NN-descent partitions and return their leaves."""
        if self.tree_init == "leaders":
            seed = (
                int(self.random_state)
                if isinstance(self.random_state, numbers.Integral)
                else int(random_state.randint(0, 2**31))
            )
            self._rp_forest = make_leader_leaves(data, seed)
            return self._rp_forest
        if self._bit_trees:
            self._rp_forest = make_forest(
                data,
                self.n_neighbors,
                n_trees,
                self.leaf_size,
                rng_state,
                random_state,
                self.n_jobs,
                self._angular_trees,
                self._bit_trees,
                max_depth=self.max_rptree_depth,
            )
            return rptree_leaf_array(self._rp_forest)

        # NN-descent only needs the forest's leaves, and the search tree is built
        # separately in prepare(), so build a leaf-only forest breadth-first
        # across all trees (parallel within each tree).
        if hasattr(data, "indptr") and not data.has_sorted_indices:
            data.sort_indices()
        forest_leaf_size = (
            self.leaf_size
            if self.leaf_size is not None
            else max(60, min(256, 5 * int(self.n_neighbors)))
        )
        seed = int(random_state.randint(0, 2**62, dtype=np.int64))

        tree_data = (
            _nan_impute_column_means(data)
            if self.metric == "nan_euclidean" and isinstance(data, np.ndarray)
            else data
        )
        codes = None
        if self._use_tree_codes(data):
            # Sides on SQ8 codes of the full data; a progressive build reuses
            # the codes (see run_nn_descent).
            codes = sq8_build_codes(data)
            self._tree_codes = codes
        elif self._projected_trees(data):
            # Build the forest on a random projection (see
            # progressive_build.project_for_trees), with more trees to make
            # up for the slightly less accurate leaves.
            tree_data = project_for_trees(
                tree_data, seed ^ 0x5DEECE66D, numba.get_num_threads()
            )
            n_trees = int(np.ceil(TREE_MULTIPLIER * n_trees))
        leaf_array = make_hybrid_leaf_array(
            tree_data,
            n_trees,
            forest_leaf_size,
            seed,
            angular=self._angular_trees,
            max_depth=self.max_rptree_depth,
            codes=codes,
        )
        del tree_data
        # Only the leaves are kept; prepare() checks for a construction forest
        # before building its graph-informed search tree.
        self._rp_forest = leaf_array
        return leaf_array

    def _use_tree_codes(self, data):
        """Whether to decide the initialisation forest's sides on SQ8 codes."""
        mode = getattr(self, "tree_codes", False)
        if mode is False or (
            mode == "auto" and getattr(self, "progressive_build", "auto") is False
        ):
            return False
        if not (
            isinstance(data, np.ndarray)
            and data.ndim == 2
            and data.dtype == np.float32
            and data.shape[1] <= MAX_CODE_BYTES
            and select_kernel(self._distance_func, data)
            in (KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT)
        ):
            return False
        if mode is True:
            return True
        # "auto": only alongside a progressive build, which reuses the codes;
        # on their own, encoding costs about what the faster forest saves.
        progressive = getattr(self, "progressive_build", "auto")
        kernel = select_kernel(self._distance_func, data)
        return progressive in (True, "sq8") or progressive_build_applies(kernel, data)

    def _projected_trees(self, data):
        """Whether to build the initialisation forest on a random projection:
        wide dense float32 data with a euclidean or angular metric, unless
        ``progressive_build=False`` (which keeps the original build)."""
        return (
            getattr(self, "progressive_build", "auto") is not False
            and isinstance(data, np.ndarray)
            and data.ndim == 2
            and data.shape[1] >= TREE_PROJECTION_MIN_DIMENSION
            and select_kernel(self._distance_func, data)
            in (KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT)
        )

    def _set_sparse_distance_func(self):
        self._is_proxy_distance = False
        metric = self.metric
        if metric in sparse.sparse_named_distances:
            if metric in sparse.sparse_fast_distance_alternatives:
                _distance_func = sparse.sparse_fast_distance_alternatives[metric][
                    "dist"
                ]
                self._distance_correction = sparse.sparse_fast_distance_alternatives[
                    metric
                ]["correction"]
            else:
                _distance_func = sparse.sparse_named_distances[metric]
        elif callable(metric):
            _distance_func = metric
        else:
            raise ValueError("Metric {} not supported for sparse data".format(metric))

        metric_kwds = self.metric_kwds
        if metric in sparse.sparse_need_n_features:
            metric_kwds = {**(metric_kwds or {}), "n_features": self._raw_data.shape[1]}
        self._dist_args = _resolve_dist_args(_distance_func, metric_kwds, 4)

        # Create a partial function for distances with arguments
        if len(self._dist_args) > 0:
            dist_args = self._dist_args

            @numba.njit()
            def _partial_dist_func(ind1, data1, ind2, data2):
                return _distance_func(ind1, data1, ind2, data2, *dist_args)

            self._distance_func = _partial_dist_func
        else:
            self._distance_func = _distance_func

    def _uses_normalized_data(self):
        # Indexes pickled before this attribute existed only normalized dot data.
        return getattr(
            self, "_normalized_data", self.metric in ("dot", "direct_cosine")
        )

    def _set_distance_func(self):
        self._is_proxy_distance = False
        if callable(self.metric):
            _distance_func = self.metric
        elif self.metric in pynnd_dist.proxy_distances:
            self._is_proxy_distance = True
            _distance_func = pynnd_dist.proxy_distances[self.metric]["proxy_dist"]
            self._true_distance_func = pynnd_dist.proxy_distances[self.metric][
                "true_dist"
            ]
        elif self.metric == "mips":
            # A euclidean index on the augmented data (see _mips_augment);
            # query() turns its squared distances into inner products.
            _distance_func = pynnd_dist.squared_euclidean
        elif self.metric in pynnd_dist.named_distances:
            if self.metric in pynnd_dist.fast_distance_alternatives:
                _distance_func = pynnd_dist.fast_distance_alternatives[self.metric][
                    "dist"
                ]
                self._distance_correction = pynnd_dist.fast_distance_alternatives[
                    self.metric
                ]["correction"]
            else:
                _distance_func = pynnd_dist.named_distances[self.metric]
            if self.metric == "cosine" and self._uses_normalized_data():
                _distance_func = pynnd_dist.alternative_dot
        else:
            raise ValueError("Metric is neither callable, " + "nor a recognised string")

        kwds = dict(self.metric_kwds) if self.metric_kwds else {}
        default_kwds = None
        if self.metric in _METRIC_ARRAY_PARAMS:
            param_name, ndim, label, default_fn = _METRIC_ARRAY_PARAMS[self.metric]
            expected_shape = (self.dim,) * ndim
            if param_name in kwds:
                arr = kwds[param_name]
                if not isinstance(arr, np.ndarray):
                    arr = np.asarray(arr, dtype=np.float32)
                if arr.shape != expected_shape:
                    raise ValueError(
                        f"{label} {param_name} must have shape {expected_shape}, "
                        f"got {arr.shape}"
                    )
                kwds[param_name] = arr
            else:
                default_kwds = {param_name: default_fn(self.dim)}

        self._dist_args = _resolve_dist_args(
            _distance_func, kwds, 2, default_kwds=default_kwds
        )

        # Create a partial function for distances with arguments
        if len(self._dist_args) > 0:
            dist_args = self._dist_args

            @numba.njit()
            def _partial_dist_func(x, y):
                return _distance_func(x, y, *dist_args)

            self._distance_func = _partial_dist_func
        else:
            self._distance_func = _distance_func

    def __getstate__(self):
        if not hasattr(self, "_search_graph"):
            self._init_search_graph()
        if not hasattr(self, "_search_function"):
            if self._is_sparse:
                self._init_sparse_search_function()
            else:
                self._init_search_function()
        result = self.__dict__.copy()
        if hasattr(self, "_rp_forest"):
            del result["_rp_forest"]
        # Rebuilt by __setstate__ (and not picklable when it wraps the cached
        # search function)
        result.pop("_search_function", None)
        result.pop("_query_finisher_fn", None)
        result.pop("_query_ones", None)
        result.pop("_fast_plan", None)
        result.pop("_sq_plan", None)
        result.pop("_sq_workspace", None)
        if "_query_workspace" in result:
            del result["_query_workspace"]
        result["_search_forest"] = tuple(
            [denumbaify_tree(tree) for tree in self._search_forest]
        )
        return result

    def __setstate__(self, d):
        # Provide defaults for attributes added in newer versions so older
        # pickled indexes remain loadable.
        d.setdefault("_mips_max_norm", None)
        d.setdefault("parallel_batch_queries", False)
        d.setdefault("quantization", None)
        d.setdefault("diversify_method", "standard")
        d.setdefault("degree_prune_aggressiveness", 1.0)
        d.setdefault("diversify_alpha", 1.0)
        d.setdefault("search_tree_leaf_size", None)
        d.setdefault("search_tree_leaf_budget", 1)
        d.setdefault("max_search_tree_depth", None)
        d.setdefault("max_rptree_depth", 200)
        d.setdefault("rerank_precision", "float32")
        d.setdefault("quantization_dims", None)
        d.setdefault("progressive_build", "auto")
        d.setdefault("propagation_width", None)
        d.setdefault("angular_trees", False)
        d.setdefault("bit_metric", False)
        d.setdefault("_is_proxy_distance", False)
        d.setdefault("_distance_correction", None)
        d.setdefault("_dist_args", ())
        d.setdefault("_min_distance", np.float32(0.0))
        metric = d.get("metric")
        if metric == "nan_euclidean" and "_nan_col_means" not in d:
            d["_nan_col_means"] = _compute_nan_column_means(d["_raw_data"])
        is_bit = metric in ("bit_hamming", "bit_jaccard") or (
            callable(metric) and d["bit_metric"]
        )
        d.setdefault("_bit_trees", is_bit)
        d.setdefault("_input_dtype", np.uint8 if d["_bit_trees"] else np.float32)
        if "rng_state" in d:
            d.setdefault("search_rng_state", d["rng_state"].copy())
        if "_vertex_order" in d:
            d["_vertex_order"] = np.ascontiguousarray(d["_vertex_order"], dtype=np.int32)
        self.__dict__ = d
        if self._is_sparse:
            self._set_sparse_distance_func()
        else:
            self._set_distance_func()
        if self.quantization is not None and self.quantization not in SQ_MODES:
            # _set_distance_func resets the proxy state that prepare() set up
            self._is_proxy_distance = True
            self._true_distance_func = self._distance_func
        self._search_forest = tuple(
            [renumbaify_tree(tree) for tree in d["_search_forest"]]
        )
        if self._is_sparse:
            self._init_sparse_search_function()
        else:
            self._init_search_function()

    def _init_search_graph(self):
        with _numba_threads(self.n_jobs):
            self._build_search_graph()

    def _build_search_graph(self):
        # Determine search tree parameters (use dedicated params or fall back to init params)
        # Independent of the construction leaf_size: VIBE sweeps show search
        # QPS flat for 24..48 point leaves and falling beyond (-4% at 96).
        search_leaf_size = (
            self.search_tree_leaf_size
            if self.search_tree_leaf_size is not None
            else DEFAULT_SEARCH_TREE_LEAF_SIZE
        )
        search_tree_depth = (
            self.max_search_tree_depth
            if self.max_search_tree_depth is not None
            else self.max_rptree_depth
        )

        if self.metric == "nan_euclidean" and not self._is_sparse:
            self._nan_col_means = _compute_nan_column_means(self._raw_data)

        query_sample = getattr(self, "_query_sample", None)
        query_tree = False
        if (
            query_sample is not None
            and self.tree_init
            and self._query_tree_leaf_size
            and not hasattr(self, "_search_forest")
        ):
            if self.verbose:
                print(ts(), "Building search tree over the query sample")
            tree_query_sample = (
                _nan_impute_with_means(query_sample, self._nan_col_means)
                if self.metric == "nan_euclidean"
                else query_sample
            )
            self._search_forest = [
                query_search_tree(
                    tree_query_sample,
                    self._query_neighbors,
                    self._raw_data.shape[0],
                    self._query_tree_leaf_size,
                    self._query_tree_entries,
                    self._query_tree_ranks,
                    self._angular_trees,
                    self.rng_state,
                    check_random_state(self.random_state),
                    self.n_jobs,
                )
            ]
            query_tree = True
            if hasattr(self, "_rp_forest"):
                del self._rp_forest

        if not hasattr(self, "_search_forest"):
            if self._rp_forest is None:
                if self.tree_init:
                    # We don't have a forest, so make a small search forest
                    current_random_state = check_random_state(self.random_state)
                    tree_data = (
                        _nan_impute_column_means(self._raw_data)
                        if self.metric == "nan_euclidean"
                        else self._raw_data
                    )
                    rp_forest = make_forest(
                        tree_data,
                        self.n_neighbors,
                        1,
                        search_leaf_size,
                        self.rng_state,
                        current_random_state,
                        self.n_jobs,
                        self._angular_trees,
                        max_depth=search_tree_depth,
                    )
                    self._search_forest = [
                        convert_tree_format(
                            tree, self._raw_data.shape[0], self._raw_data.shape[1]
                        )
                        for tree in rp_forest
                    ]
                else:
                    self._search_forest = []
            else:
                # Build the graph-informed hub search tree (in parallel)
                if self.verbose:
                    print(ts(), "Building hub-based search tree")

                if self.quantization == "binary" and hasattr(self, "_quantized_data"):
                    tree_data = self._quantized_data
                    self._bit_trees = True
                elif self.metric == "nan_euclidean":
                    tree_data = _nan_impute_column_means(self._raw_data)
                else:
                    tree_data = self._raw_data
                del self._rp_forest
                self._search_forest = [
                    make_hub_search_tree(
                        tree_data,
                        self._neighbor_graph[0],
                        leaf_size=search_leaf_size,
                        max_depth=search_tree_depth,
                        angular=self._angular_trees and not self._bit_trees,
                        seed=int(self.rng_state[0]),
                    )
                ]

        nnz_pre_diversify = np.sum(self._neighbor_graph[0] >= 0)
        if self._is_sparse:
            if self.compressed:
                diversified_rows, diversified_data = sparse.diversify(
                    self._neighbor_graph[0],
                    self._neighbor_graph[1],
                    self._raw_data.indices,
                    self._raw_data.indptr,
                    self._raw_data.data,
                    self._distance_func,
                    self.rng_state,
                    self.diversify_prob,
                )
            else:
                diversified_rows, diversified_data = sparse.diversify(
                    self._neighbor_graph[0].copy(),
                    self._neighbor_graph[1].copy(),
                    self._raw_data.indices,
                    self._raw_data.indptr,
                    self._raw_data.data,
                    self._distance_func,
                    self.rng_state,
                    self.diversify_prob,
                )
        else:
            if self.diversify_method == "degree_aware":
                # Use degree-aware diversification
                max_degree = int(self.prune_degree_multiplier * self.n_neighbors)
                if self.compressed:
                    diversified_rows, diversified_data = diversify_degree_aware(
                        self._neighbor_graph[0],
                        self._neighbor_graph[1],
                        self._raw_data,
                        self._distance_func,
                        max_degree,
                        self.degree_prune_aggressiveness,
                        self.diversify_prob,
                    )
                else:
                    diversified_rows, diversified_data = diversify_degree_aware(
                        self._neighbor_graph[0].copy(),
                        self._neighbor_graph[1].copy(),
                        self._raw_data,
                        self._distance_func,
                        max_degree,
                        self.degree_prune_aggressiveness,
                        self.diversify_prob,
                    )
            else:
                # Standard diversification
                if self.compressed:
                    rows, dists = self._neighbor_graph
                else:
                    rows = self._neighbor_graph[0].copy()
                    dists = self._neighbor_graph[1].copy()
                kernel = select_kernel(self._distance_func, self._raw_data)
                # Both distances behave like squared distances, so an alpha
                # relaxation of the (unsquared) distance is alpha**2 here.
                relax = np.float32(getattr(self, "diversify_alpha", 1.0)) ** 2
                if kernel == KERNEL_SQEUCLIDEAN:
                    diversified_rows, diversified_data = diversify_squared_euclidean(
                        rows, dists, self._raw_data, self.rng_state, self.diversify_prob,
                        relax,
                    )
                elif kernel == KERNEL_ALT_DOT:
                    diversified_rows, diversified_data = diversify_alternative_dot(
                        rows, dists, self._raw_data, self.rng_state, self.diversify_prob,
                        relax,
                    )
                elif self._distance_func is pynnd_dist.proxy_inner_product:
                    diversified_rows, diversified_data = diversify_proxy_inner_product(
                        rows, dists, self._raw_data, self.rng_state, self.diversify_prob
                    )
                elif self._distance_func is pynnd_dist.alternative_inner_product:
                    diversified_rows, diversified_data = (
                        diversify_alternative_inner_product(
                            rows, dists, self._raw_data, self.rng_state,
                            self.diversify_prob,
                        )
                    )
                else:
                    diversified_rows, diversified_data = diversify(
                        rows,
                        dists,
                        self._raw_data,
                        self._distance_func,
                        self.rng_state,
                        self.diversify_prob,
                    )

        if query_sample is not None and self._query_edges > 0:
            if self.verbose:
                print(ts(), "Adding query-induced edges")
            extra_indices, extra_distances = query_induced_edges(
                self._raw_data,
                self._distance_func,
                self._query_neighbors,
                self._query_edge_candidates,
                self._query_edges,
                self._query_edge_pivots,
            )
            diversified_rows, diversified_data = merge_edge_rows(
                np.ascontiguousarray(diversified_rows, dtype=np.int32),
                np.ascontiguousarray(diversified_data, dtype=np.float32),
                extra_indices,
                extra_distances,
            )

        # Preserve any distance 0 points
        diversified_data[diversified_data == 0.0] = FLOAT32_EPS

        # Union of forward and reverse edges, without self loops, degree pruned.
        # (The forward rows are already diversified; a further "reverse"
        # diversification pass was effectively a no-op and has been dropped.)
        max_degree = int(np.round(self.prune_degree_multiplier * self.n_neighbors))
        graph_indptr, graph_indices, self._min_distance = build_search_graph(
            diversified_rows, diversified_data, max_degree
        )

        if query_sample is not None:
            if (
                self._query_pca
                and self.quantization in SQ_MODES
                and getattr(self, "quantization_dims", None) is not None
            ):
                # Kept (a sample of it) until the quantization projection is fitted
                rng = np.random.default_rng(int(self.rng_state[0]) & 0x7FFFFFFF)
                rows = np.arange(query_sample.shape[0])
                if rows.shape[0] > 100_000:
                    rows = np.sort(rng.choice(rows.shape[0], 100_000, replace=False))
                self._query_pca_sample = query_sample[rows]
            del self._query_sample, self._query_neighbors
            self._query_sample_used = True

        if self.verbose:
            print(
                ts(),
                "Search graph has {} edges after symmetrisation and degree "
                "pruning (from {} forward edges)".format(
                    graph_indices.shape[0], nnz_pre_diversify
                ),
            )

        self._visited = np.zeros(
            (self._raw_data.shape[0] // 8) + 1, dtype=np.uint8, order="C"
        )

        # reorder: vertices are numbered so that graph neighbours get nearby indices
        # (reverse Cuthill-McKee on the search graph), so the rows a search touches
        # when it expands a vertex sit close together in memory. The rp-tree leaf
        # order (``_vertex_order_method = "tree"``) is kept as an alternative.
        if self.verbose:
            print(ts(), "Resorting data and graph")

        if self.tree_init:
            self._vertex_order = self._search_forest[0].indices
            # A query search tree's leaves need not list every point once, so its
            # order cannot be the vertex order.
            if getattr(self, "_vertex_order_method", "rcm") == "rcm" or query_tree:
                graph = csr_array(
                    (
                        np.ones(graph_indices.shape[0], dtype=np.uint8),
                        graph_indices,
                        graph_indptr,
                    ),
                    shape=(self._raw_data.shape[0], self._raw_data.shape[0]),
                )
                self._vertex_order = reverse_cuthill_mckee(graph, symmetric_mode=False)
            graph_indptr, graph_indices = permute_graph(
                graph_indptr, graph_indices, self._vertex_order
            )

            if self._is_sparse:
                self._raw_data = self._raw_data[self._vertex_order, :]
            else:
                self._raw_data = permute_rows(self._raw_data, self._vertex_order)
                if hasattr(self, "_quantized_data"):
                    self._quantized_data = permute_rows(
                        self._quantized_data, self._vertex_order
                    )
                if hasattr(self, "_quantized_inv_norms"):
                    self._quantized_inv_norms = np.ascontiguousarray(
                        self._quantized_inv_norms[self._vertex_order]
                    )

            tree_order = np.argsort(self._vertex_order)
            self._search_forest = tuple(
                resort_tree_indices(tree, tree_order)
                for tree in self._search_forest[:1]
            )
        else:
            self._vertex_order = np.arange(self._raw_data.shape[0], dtype=np.int32)
        # Query results are mapped through _vertex_order: keep them int32
        self._vertex_order = np.ascontiguousarray(self._vertex_order, dtype=np.int32)

        n_vertices = self._raw_data.shape[0]
        self._search_graph = csr_array(
            (
                np.ones(graph_indices.shape[0], dtype=np.uint8),
                graph_indices,
                graph_indptr,
            ),
            shape=(n_vertices, n_vertices),
        )
        self._search_graph.has_sorted_indices = True

        if self.compressed:
            if self.verbose:
                print(ts(), "Compressing index by removing unneeded attributes")
            if hasattr(self, "_rp_forest"):
                del self._rp_forest
            del self._neighbor_graph

    @staticmethod
    def _compute_max_data_norm(data):
        return np.float32(np.sqrt(np.max(np.einsum("ij,ij->i", data, data))))

    def _init_cached_search_function(self):
        """Use the shared, disk-cached search function where it applies.

        Returns True if the cached search function was installed, in which case
        no per-index compilation is needed.
        """
        if (
            self.quantization is not None
            or not self.tree_init
            or self._bit_trees
            or self._is_sparse
        ):
            return False
        data = self._raw_data
        if not (
            isinstance(data, np.ndarray)
            and data.dtype == np.float32
            and data.ndim == 2
            and data.flags.c_contiguous
        ):
            return False
        min_distance = self._min_distance
        if self.metric == "proxy_inner_product":
            kernel = KERNEL_PROXY_IP_QUERY
            self._max_data_norm = self._compute_max_data_norm(data)
            min_distance = np.float32(0.0)
        else:
            kernel = select_kernel(self._distance_func, data)
            if kernel == 0:
                return False

        angular_query = self.metric in ("cosine", "direct_cosine", "dot")
        self._search_function = make_cached_search_function(
            data,
            self._search_graph.indptr,
            self._search_graph.indices,
            self._search_forest,
            self.search_tree_leaf_budget,
            self.n_neighbors,
            min_distance,
            angular_query,
            angular_query,
            kernel,
            self.parallel_batch_queries,
            prefetch_lines=getattr(self, "_prefetch_lines", None),
            adjacency_lines=getattr(self, "_adjacency_lines", None),
            route_centroids=getattr(self, "_route_centroids", None),
            route_bias=getattr(self, "_route_bias", None),
            graph_layout=getattr(self, "_graph_layout", "padded"),
        )
        self._uses_cached_search = True
        # The cached search leaves the visited set clear after each query, and
        # so needs it clear before the first (another search may have left it
        # marked). A parallel batch search has one per thread.
        self._visited = parallel_visited(
            data.shape[0], numba.get_num_threads() if self.parallel_batch_queries else 1
        )
        self._deheap_function = (
            deheap_sort_parallel if self.parallel_batch_queries else deheap_sort_serial
        )
        if hasattr(rerank, "py_func"):
            self._rerank_function = numba.njit(
                parallel=self.parallel_batch_queries, fastmath=True
            )(rerank.py_func)
        else:
            self._rerank_function = rerank

        # Make sure everything is compiled (or loaded from cache) up front
        inds, dists, _ = self._search_function(
            data[:1],
            data[:1],
            np.ones(1, dtype=np.float32),
            make_heap(1, 5),
            5,
            0.0,
            self._visited,
            False,
            self.search_rng_state,
        )
        _ = self._deheap_function(inds, dists)
        return True

    def _init_search_function(self):

        if self.verbose:
            print(ts(), "Building and compiling search function")

        if self.quantization in SQ_MODES:
            self._init_sq_search_function()
            return

        # The shared, disk-cached search function is used unless
        # prepare(compile_search=True) asked for a specialised one; this also
        # covers query() building the search function, and indexes pickled
        # before this option existed.
        if not getattr(self, "_compile_search", False):
            if self._init_cached_search_function():
                self._build_fast_query_plan()
                return
        self._uses_cached_search = False
        if getattr(self, "_route_centroids", None) is not None:
            raise ValueError(
                "a routed search forest needs the cached search function (dense "
                "float32 data, euclidean, cosine or dot, compile_search=False)"
            )

        if self.tree_init:
            n_search_trees = len(self._search_forest)
            max_tree_nodes = max(tree.children.shape[0] for tree in self._search_forest)
            tree_dimension = self._search_forest[0].hyperplanes.shape[1]
            tree_hyperplanes = np.zeros(
                (n_search_trees, max_tree_nodes, tree_dimension),
                dtype=self._search_forest[0].hyperplanes.dtype,
            )
            tree_offsets = np.zeros(
                (n_search_trees, max_tree_nodes),
                dtype=self._search_forest[0].offsets.dtype,
            )
            tree_children = np.full(
                (n_search_trees, max_tree_nodes, 2), -1, dtype=np.int32
            )
            tree_indices = np.empty(
                (n_search_trees, self._raw_data.shape[0]), dtype=np.int32
            )

            for tree_num, tree in enumerate(self._search_forest):
                n_nodes = tree.children.shape[0]
                tree_hyperplanes[tree_num, :n_nodes] = tree.hyperplanes
                tree_offsets[tree_num, :n_nodes] = tree.offsets
                tree_children[tree_num, :n_nodes] = tree.children
                tree_indices[tree_num] = tree.indices

            if self._bit_trees:

                @numba.njit(
                    [
                        numba.types.Array(numba.types.int32, 1, "C", readonly=True)(
                            numba.types.Array(numba.types.uint8, 1, "C", readonly=True),
                            numba.types.int32,
                            numba.types.Array(
                                numba.types.int64, 1, "C", readonly=False
                            ),
                        )
                    ],
                    locals={"node": numba.types.uint32, "side": numba.types.boolean},
                )
                def tree_search_closure(point, tree_num, rng_state):
                    node = 0
                    while tree_children[tree_num, node, 0] > 0:
                        side = select_side_bit(
                            tree_hyperplanes[tree_num, node],
                            tree_offsets[tree_num, node],
                            point,
                            rng_state,
                        )
                        if side == 0:
                            node = tree_children[tree_num, node, 0]
                        else:
                            node = tree_children[tree_num, node, 1]

                    return -tree_children[tree_num, node]

            else:

                @numba.njit(
                    [
                        numba.types.Array(numba.types.int32, 1, "C", readonly=True)(
                            numba.types.Array(
                                numba.types.float32, 1, "C", readonly=True
                            ),
                            numba.types.int32,
                            numba.types.Array(
                                numba.types.int64, 1, "C", readonly=False
                            ),
                        )
                    ],
                    locals={"node": numba.types.uint32, "side": numba.types.boolean},
                )
                def tree_search_closure(point, tree_num, rng_state):
                    node = 0
                    while tree_children[tree_num, node, 0] > 0:
                        side = select_side(
                            tree_hyperplanes[tree_num, node],
                            tree_offsets[tree_num, node],
                            point,
                            rng_state,
                        )
                        if side == 0:
                            node = tree_children[tree_num, node, 0]
                        else:
                            node = tree_children[tree_num, node, 1]

                    return -tree_children[tree_num, node]

            self._tree_search = tree_search_closure

            if self.search_tree_leaf_budget > 1 and self._bit_trees:
                raise ValueError(
                    "search_tree_leaf_budget > 1 is currently supported for dense "
                    "floating-point search trees only"
                )

            tree_leaf_budget = self.search_tree_leaf_budget
            max_tree_nodes = tree_children.shape[1]

            @numba.njit(fastmath=True)
            def tree_spill_search_closure(point, rng_state, leaves):
                """Return up to ``tree_leaf_budget`` leaves by margin-ranked spill."""
                frontier_priorities = np.empty(max_tree_nodes, dtype=np.float32)
                frontier_nodes = np.empty(max_tree_nodes, dtype=np.int32)
                frontier_size = 1
                frontier_priorities[0] = 0.0
                frontier_nodes[0] = 0
                leaf_count = 0

                while leaf_count < tree_leaf_budget and frontier_size > 0:
                    best = 0
                    for frontier_index in range(1, frontier_size):
                        if (
                            frontier_priorities[frontier_index]
                            < frontier_priorities[best]
                        ):
                            best = frontier_index

                    priority = frontier_priorities[best]
                    node = frontier_nodes[best]
                    frontier_size -= 1
                    frontier_priorities[best] = frontier_priorities[frontier_size]
                    frontier_nodes[best] = frontier_nodes[frontier_size]

                    if tree_children[0, node, 0] <= 0:
                        leaves[leaf_count, 0] = -tree_children[0, node, 0]
                        leaves[leaf_count, 1] = -tree_children[0, node, 1]
                        leaf_count += 1
                        continue

                    margin = tree_offsets[0, node]
                    for dimension in range(point.shape[0]):
                        margin += (
                            tree_hyperplanes[0, node, dimension] * point[dimension]
                        )

                    if abs(margin) < 1.0e-8:
                        primary_side = np.abs(tau_rand_int(rng_state)) % 2
                    elif margin > 0.0:
                        primary_side = 0
                    else:
                        primary_side = 1

                    alternate_side = 1 - primary_side
                    frontier_priorities[frontier_size] = priority
                    frontier_nodes[frontier_size] = tree_children[0, node, primary_side]
                    frontier_size += 1
                    frontier_priorities[frontier_size] = max(priority, abs(margin))
                    frontier_nodes[frontier_size] = tree_children[
                        0, node, alternate_side
                    ]
                    frontier_size += 1

                return leaf_count

        else:

            @numba.njit()
            def tree_search_closure(point, tree_num, rng_state):
                return (0, 0)

            self._tree_search = tree_search_closure
            tree_indices = np.zeros((1, 1), dtype=np.int32)
            n_search_trees = 0
            tree_leaf_budget = 1

            @numba.njit
            def tree_spill_search_closure(point, rng_state, leaves):
                return 0

        if self.quantization is not None:
            data = self._quantized_data
            dist = self._quantized_distance_func
        else:
            data = self._raw_data
            dist = self._distance_func

        if self.quantization == "int8":
            data_inv_norms = self._quantized_inv_norms
            if self.metric == "cosine":
                int8_dist = pynnd_dist.quantized_int8_alternative_cosine_with_norms
            elif self.metric == "direct_cosine":
                int8_dist = pynnd_dist.quantized_int8_direct_cosine_with_norms
            else:
                int8_dist = pynnd_dist.quantized_int8_alternative_dot_with_norms

            @numba.njit(inline="always", fastmath=True)
            def distance_func(a, b, inv_norm_a, inv_norm_b):
                return int8_dist(a, b, inv_norm_a, inv_norm_b)

        elif self.metric == "proxy_inner_product":
            # Search ranks by inner product; query() passes 1 / (|q| * max |y|)
            data_inv_norms = np.ones(data.shape[0], dtype=np.float32)
            self._max_data_norm = self._compute_max_data_norm(data)
            query_dist = pynnd_dist.proxy_inner_product_query

            @numba.njit(inline="always", fastmath=True)
            def distance_func(a, b, inv_scale_a, inv_norm_b):
                return query_dist(a, b, inv_scale_a)

        else:
            data_inv_norms = np.ones(data.shape[0], dtype=np.float32)

            @numba.njit(inline="always", fastmath=True)
            def distance_func(a, b, inv_norm_a, inv_norm_b):
                return dist(a, b)

        indptr = self._search_graph.indptr
        indices = self._search_graph.indices
        n_neighbors = self.n_neighbors
        parallel_search = self.parallel_batch_queries
        if self.metric == "proxy_inner_product":
            # The query distance is never below 0, unlike the graph's proxy
            min_distance = np.float32(0.0)
        else:
            min_distance = self._min_distance

        if dist == pynnd_dist.bit_hamming or dist == pynnd_dist.bit_jaccard:
            data_type = numba.types.uint8[::1]
            query_data_type = numba.types.uint8[::1]
        elif self.quantization == "uint8" or self.quantization == "uint4":
            data_type = numba.types.uint8[::1]
            query_data_type = numba.types.float32[::1]
        elif self.quantization == "int8":
            data_type = numba.types.int8[::1]
            query_data_type = numba.types.int8[::1]
        else:
            data_type = numba.types.float32[::1]
            query_data_type = numba.types.float32[::1]

        if self.quantization == "int8":
            # The signed codes are scale-invariant under cosine correction.
            # Normalizing them here would both be redundant and overflow int8.
            normalize_query = False
        elif self.metric in (
            "cosine",
            "direct_cosine",
            "dot",
        ):
            normalize_query = True
        else:
            normalize_query = False

        tree_normalize_query = self.metric in ("cosine", "direct_cosine", "dot")
        bit_trees = self._bit_trees

        # Batched 1x4 distances during graph traversal (dense float32 only).
        if self.quantization is None:
            search_kernel = select_kernel(dist, data)
        else:
            search_kernel = 0

        @numba.njit(
            fastmath=True,
            locals={
                "current_query": query_data_type,
                "i": numba.types.uint32,
                "j": numba.types.uint32,
                "heap_priorities": numba.types.float32[::1],
                "heap_indices": numba.types.int32[::1],
                "candidate": numba.types.int32,
                "vertex": numba.types.int32,
                "d": numba.types.float32,
                "d_vertex": numba.types.float32,
                "visited": numba.types.uint8[::1],
                "indices": numba.types.int32[::1],
                "indptr": numba.types.int32[::1],
                "data": data_type,
                "heap_size": numba.types.int16,
                "distance_scale": numba.types.float32,
                "distance_bound": numba.types.float32,
                "seed_scale": numba.types.float32,
            },
            parallel=self.parallel_batch_queries,
        )
        def search_closure(
            query_points,
            tree_query_points,
            query_inv_norms,
            result,
            k,
            epsilon,
            visited,
            query_is_normalized,
            rng_state,
        ):

            internal_rng_state = np.copy(rng_state)

            for i in numba.prange(query_points.shape[0]):
                # Avoid races on visited if parallel
                if parallel_search:
                    visited_nodes = np.zeros_like(visited)
                else:
                    visited_nodes = visited
                    visited_nodes[:] = 0

                heap_priorities = result[1][i]
                heap_indices = result[0][i]
                heap_priorities[:] = np.inf
                heap_indices[:] = -1

                if normalize_query and not query_is_normalized:
                    norm = np.sqrt((query_points[i] ** 2).sum())
                    if norm > 0.0:
                        current_query = query_points[i] / norm
                    else:
                        continue
                else:
                    current_query = query_points[i]

                query_inv_norm = query_inv_norms[i]

                if bit_trees:
                    tree_current_query = current_query
                elif tree_normalize_query:
                    # Zero queries have no defined angle; searching with them
                    # would visit the whole graph, so leave their row empty.
                    tree_norm = np.sqrt((tree_query_points[i] ** 2).sum())
                    if tree_norm == 0.0:
                        continue
                    if query_is_normalized:
                        tree_current_query = tree_query_points[i]
                    else:
                        tree_current_query = tree_query_points[i] / tree_norm
                else:
                    tree_current_query = tree_query_points[i]
                seed_set = [(np.float32(np.inf), np.int32(-1)) for j in range(0)]
                # heapq.heapify(seed_set)

                ############ Init from all retained trees ################
                n_initial_points = 0
                if tree_leaf_budget == 1:
                    for tree_num in range(n_search_trees):
                        index_bounds = tree_search_closure(
                            tree_current_query, tree_num, internal_rng_state
                        )
                        candidate_indices = tree_indices[
                            tree_num, index_bounds[0] : index_bounds[1]
                        ]

                        for j in range(candidate_indices.shape[0]):
                            candidate = candidate_indices[j]
                            if check_and_mark_visited(visited_nodes, candidate) == 0:
                                d = np.float32(
                                    distance_func(
                                        current_query,
                                        data[candidate],
                                        query_inv_norm,
                                        data_inv_norms[candidate],
                                    )
                                )
                                simple_heap_push(
                                    heap_priorities, heap_indices, d, candidate
                                )
                                heapq.heappush(seed_set, (d, candidate))
                                n_initial_points += 1
                else:
                    leaf_bounds = np.empty((tree_leaf_budget, 2), dtype=np.int32)
                    leaf_count = tree_spill_search_closure(
                        tree_current_query, internal_rng_state, leaf_bounds
                    )
                    for leaf_num in range(leaf_count):
                        candidate_indices = tree_indices[
                            0, leaf_bounds[leaf_num, 0] : leaf_bounds[leaf_num, 1]
                        ]
                        for j in range(candidate_indices.shape[0]):
                            candidate = candidate_indices[j]
                            if check_and_mark_visited(visited_nodes, candidate) == 0:
                                d = np.float32(
                                    distance_func(
                                        current_query,
                                        data[candidate],
                                        query_inv_norm,
                                        data_inv_norms[candidate],
                                    )
                                )
                                simple_heap_push(
                                    heap_priorities, heap_indices, d, candidate
                                )
                                heapq.heappush(seed_set, (d, candidate))
                                n_initial_points += 1

                ############ Random samples if needed ################
                n_random_samples = min(k, n_neighbors) - n_initial_points

                if n_random_samples > 0:
                    for j in range(n_random_samples):
                        candidate = np.int32(
                            np.abs(tau_rand_int(internal_rng_state)) % data.shape[0]
                        )
                        if check_and_mark_visited(visited_nodes, candidate) == 0:
                            d = np.float32(
                                distance_func(
                                    current_query,
                                    data[candidate],
                                    query_inv_norm,
                                    data_inv_norms[candidate],
                                )
                            )
                            simple_heap_push(
                                heap_priorities, heap_indices, d, candidate
                            )
                            heapq.heappush(seed_set, (d, candidate))

                ############ Search ##############
                distance_bound = _distance_bound(
                    heap_priorities, heap_indices, epsilon, min_distance
                )

                # Find smallest seed point
                d_vertex, vertex = heapq.heappop(seed_set)
                pending = np.empty(4, dtype=np.int32)
                pending_d = np.empty(4, dtype=np.float32)

                while d_vertex < distance_bound:
                    if search_kernel != 0:
                        # Collect unvisited neighbours four at a time and compute
                        # their distances together, then consider them in the
                        # original order so the search path is unchanged.
                        n_pending = 0
                        for j in range(indptr[vertex], indptr[vertex + 1]):
                            candidate = indices[j]
                            if check_and_mark_visited(visited_nodes, candidate) == 0:
                                pending[n_pending] = candidate
                                n_pending += 1
                                if n_pending == 4:
                                    four_distances(
                                        current_query,
                                        data,
                                        pending,
                                        pending_d,
                                        search_kernel,
                                    )
                                    for r in range(4):
                                        d = pending_d[r]
                                        if d < distance_bound:
                                            simple_heap_push(
                                                heap_priorities,
                                                heap_indices,
                                                d,
                                                pending[r],
                                            )
                                            heapq.heappush(seed_set, (d, pending[r]))
                                            distance_bound = _distance_bound(
                                                heap_priorities, heap_indices, epsilon, min_distance
                                            )
                                    n_pending = 0
                        for r in range(n_pending):
                            d = np.float32(dist(current_query, data[pending[r]]))
                            if d < distance_bound:
                                simple_heap_push(
                                    heap_priorities, heap_indices, d, pending[r]
                                )
                                heapq.heappush(seed_set, (d, pending[r]))
                                distance_bound = _distance_bound(
                                    heap_priorities, heap_indices, epsilon, min_distance
                                )
                    else:
                        for j in range(indptr[vertex], indptr[vertex + 1]):
                            candidate = indices[j]
                            if check_and_mark_visited(visited_nodes, candidate) == 0:
                                d = np.float32(
                                distance_func(
                                    current_query,
                                    data[candidate],
                                    query_inv_norm,
                                    data_inv_norms[candidate],
                                )
                            )
                                if d < distance_bound:
                                    simple_heap_push(
                                        heap_priorities, heap_indices, d, candidate
                                    )
                                    heapq.heappush(seed_set, (d, candidate))
                                    # Update bound
                                    distance_bound = _distance_bound(
                                        heap_priorities, heap_indices, epsilon, min_distance
                                    )

                    # find new smallest seed point
                    if len(seed_set) == 0:
                        break
                    else:
                        d_vertex, vertex = heapq.heappop(seed_set)

            return result

        self._search_function = search_closure
        self._deheap_function = (
            deheap_sort_parallel if self.parallel_batch_queries else deheap_sort_serial
        )

        if hasattr(rerank, "py_func"):
            self._rerank_function = numba.njit(
                parallel=self.parallel_batch_queries, fastmath=True
            )(rerank.py_func)
        else:
            self._rerank_function = rerank

        # Force compilation of the search function (hardcoded k, epsilon)
        query_data = (
            self._raw_data[:1]
            if self.quantization not in ("binary", "int8")
            else self._quantized_data[:1]
        )
        inds, dists, _ = self._search_function(
            query_data,
            self._raw_data[:1],
            (
                self._quantized_inv_norms[:1]
                if self.quantization == "int8"
                else np.ones(1, dtype=np.float32)
            ),
            make_heap(1, 5),
            5,
            0.0,
            self._visited,
            False,
            self.search_rng_state,
        )
        _ = self._deheap_function(inds, dists)
        self._build_fast_query_plan()

    def _init_sparse_search_function(self):

        if self.verbose:
            print(ts(), "Building and compiling sparse search function")

        if self.tree_init:
            # Older indexes (and convert_tree_format) store padded hyperplanes
            tree = self._search_forest[0]
            if not isinstance(tree.hyperplanes, tuple):
                tree = tree._replace(
                    hyperplanes=sparse_hyperplanes_to_ragged(tree.hyperplanes)
                )
                self._search_forest = (tree,) + tuple(self._search_forest[1:])
            plane_ptr, plane_inds, plane_vals = tree.hyperplanes
            tree_offsets = self._search_forest[0].offsets
            tree_indices = self._search_forest[0].indices
            tree_children = self._search_forest[0].children

            @numba.njit(
                [
                    numba.types.Array(numba.types.int32, 1, "C", readonly=True)(
                        numba.types.Array(numba.types.int32, 1, "C", readonly=True),
                        numba.types.Array(numba.types.float32, 1, "C", readonly=True),
                        numba.types.Array(numba.types.int64, 1, "C", readonly=False),
                    )
                ],
                locals={"node": numba.types.uint32, "side": numba.types.boolean},
            )
            def sparse_tree_search_closure(point_inds, point_data, rng_state):
                node = 0
                while tree_children[node, 0] > 0:
                    side = sparse_select_side_ragged(
                        plane_inds[plane_ptr[node] : plane_ptr[node + 1]],
                        plane_vals[plane_ptr[node] : plane_ptr[node + 1]],
                        tree_offsets[node],
                        point_inds,
                        point_data,
                        rng_state,
                    )
                    if side == 0:
                        node = tree_children[node, 0]
                    else:
                        node = tree_children[node, 1]

                return -tree_children[node]

            self._tree_search = sparse_tree_search_closure
        else:

            @numba.njit()
            def sparse_tree_search_closure(point_inds, point_data, rng_state):
                return (0, 0)

            self._tree_search = sparse_tree_search_closure
            tree_indices = np.zeros(1, dtype=np.int64)

        from pynndescent.distances import alternative_dot, alternative_cosine

        data_inds = self._raw_data.indices
        data_indptr = self._raw_data.indptr
        data_data = self._raw_data.data
        indptr = self._search_graph.indptr
        indices = self._search_graph.indices
        dist = self._distance_func
        n_neighbors = self.n_neighbors
        parallel_search = self.parallel_batch_queries

        @numba.njit(
            fastmath=True,
            locals={
                "current_query": numba.types.float32[::1],
                "i": numba.types.uint32,
                "heap_priorities": numba.types.float32[::1],
                "heap_indices": numba.types.int32[::1],
                "candidate": numba.types.int32,
                "d": numba.types.float32,
                "visited": numba.types.uint8[::1],
                "indices": numba.types.int32[::1],
                "indptr": numba.types.int32[::1],
                "data": numba.types.float32[:, ::1],
                "heap_size": numba.types.int16,
                "distance_scale": numba.types.float32,
                "seed_scale": numba.types.float32,
            },
            parallel=self.parallel_batch_queries,
        )
        def search_closure(
            query_inds, query_indptr, query_data, k, epsilon, visited, rng_state
        ):

            n_query_points = query_indptr.shape[0] - 1
            n_index_points = data_indptr.shape[0] - 1
            result = make_heap(n_query_points, k)
            distance_scale = 1.0 + epsilon
            internal_rng_state = np.copy(rng_state)

            for i in numba.prange(n_query_points):
                # Avoid races on visited if parallel
                if parallel_search:
                    visited_nodes = np.zeros_like(visited)
                else:
                    visited_nodes = visited
                    visited_nodes[:] = 0

                current_query_inds = query_inds[query_indptr[i] : query_indptr[i + 1]]
                current_query_data = query_data[query_indptr[i] : query_indptr[i + 1]]

                if dist == alternative_dot or dist == alternative_cosine:
                    norm = np.sqrt((current_query_data**2).sum())
                    if norm > 0.0:
                        current_query_data = current_query_data / norm
                    else:
                        continue

                heap_priorities = result[1][i]
                heap_indices = result[0][i]
                seed_set = [(np.float32(np.inf), np.int32(-1)) for j in range(0)]
                heapq.heapify(seed_set)

                ############ Init ################
                index_bounds = sparse_tree_search_closure(
                    current_query_inds, current_query_data, internal_rng_state
                )
                candidate_indices = tree_indices[index_bounds[0] : index_bounds[1]]

                n_initial_points = candidate_indices.shape[0]
                n_random_samples = min(k, n_neighbors) - n_initial_points

                for j in range(n_initial_points):
                    candidate = candidate_indices[j]

                    from_inds = data_inds[
                        data_indptr[candidate] : data_indptr[candidate + 1]
                    ]
                    from_data = data_data[
                        data_indptr[candidate] : data_indptr[candidate + 1]
                    ]

                    d = np.float32(
                        dist(
                            from_inds, from_data, current_query_inds, current_query_data
                        )
                    )
                    # indices are guaranteed different
                    simple_heap_push(heap_priorities, heap_indices, d, candidate)
                    heapq.heappush(seed_set, (d, candidate))
                    mark_visited(visited_nodes, candidate)

                if n_random_samples > 0:
                    for j in range(n_random_samples):
                        candidate = np.int32(
                            np.abs(tau_rand_int(internal_rng_state)) % n_index_points
                        )
                        if check_and_mark_visited(visited_nodes, candidate) == 0:
                            from_inds = data_inds[
                                data_indptr[candidate] : data_indptr[candidate + 1]
                            ]
                            from_data = data_data[
                                data_indptr[candidate] : data_indptr[candidate + 1]
                            ]

                            d = np.float32(
                                dist(
                                    from_inds,
                                    from_data,
                                    current_query_inds,
                                    current_query_data,
                                )
                            )

                            simple_heap_push(
                                heap_priorities, heap_indices, d, candidate
                            )
                            heapq.heappush(seed_set, (d, candidate))

                ############ Search ##############
                distance_bound = distance_scale * heap_priorities[0]

                # Find smallest seed point
                d_vertex, vertex = heapq.heappop(seed_set)

                while d_vertex < distance_bound:

                    for j in range(indptr[vertex], indptr[vertex + 1]):

                        candidate = indices[j]

                        if check_and_mark_visited(visited_nodes, candidate) == 0:

                            from_inds = data_inds[
                                data_indptr[candidate] : data_indptr[candidate + 1]
                            ]
                            from_data = data_data[
                                data_indptr[candidate] : data_indptr[candidate + 1]
                            ]

                            d = np.float32(
                                dist(
                                    from_inds,
                                    from_data,
                                    current_query_inds,
                                    current_query_data,
                                )
                            )

                            if d < distance_bound:
                                simple_heap_push(
                                    heap_priorities, heap_indices, d, candidate
                                )
                                heapq.heappush(seed_set, (d, candidate))
                                # Update bound
                                distance_bound = distance_scale * heap_priorities[0]

                    # find new smallest seed point
                    if len(seed_set) == 0:
                        break
                    else:
                        d_vertex, vertex = heapq.heappop(seed_set)

            return result

        self._search_function = search_closure
        self._deheap_function = (
            deheap_sort_parallel if self.parallel_batch_queries else deheap_sort_serial
        )

        # Force compilation of the search function (hardcoded k, epsilon)
        query_data = self._raw_data[:1]
        inds, dists, _ = self._search_function(
            query_data.indices,
            query_data.indptr,
            query_data.data,
            5,
            0.0,
            self._visited,
            self.search_rng_state,
        )
        _ = self._deheap_function(inds, dists)
        self._build_fast_query_plan()

    @property
    def neighbor_graph(self):
        """The approximate k-nearest neighbor graph of the training data.

        Returns
        -------
        indices, distances: array (n_samples, n_neighbors), array (n_samples, n_neighbors)
            For each training point, the indices of its approximate nearest
            neighbors and the distances to them, sorted by increasing distance.
            Each point is listed as its own first neighbor (at distance 0). Rows
            with fewer neighbors found are padded with -1 indices. Returns None,
            with a warning, for compressed indexes. Not available for
            ``metric='mips'``.
        """
        if self._mips_max_norm is not None:
            # The graph holds euclidean neighbours of the augmented points, whose
            # distances |x' - y'|**2 = 2 M**2 - 2 <x, y> - 2 a_x a_y depend on
            # the appended features a; it is not an inner-product k-NN graph.
            raise NotImplementedError(
                "metric='mips' indexes have no inner-product neighbor graph; "
                "query the index with its data for one"
            )
        if self.compressed and not hasattr(self, "_neighbor_graph"):
            warn("Compressed indexes do not have neighbor graph information.")
            return None
        if self._distance_correction is not None:
            indices = self._neighbor_graph[0].copy()
            distances = self._distance_correction(self._neighbor_graph[1])
        else:
            indices = self._neighbor_graph[0].copy()
            distances = self._neighbor_graph[1].copy()

        # Re-insert self-loops at position 0 for backward compatibility.
        # Internally, NN-descent now stores k real neighbors (no self-loops),
        # but the public API has always returned self as the nearest neighbor.
        # Shift all neighbors right by one (dropping the furthest) and insert self.
        indices[:, 1:] = indices[:, :-1]
        distances[:, 1:] = distances[:, :-1]
        indices[:, 0] = np.arange(indices.shape[0], dtype=indices.dtype)
        distances[:, 0] = 0.0

        return (indices, distances)

    def compress_index(self):
        """Prepare the index, then discard data needed only for construction.

        The k-NN graph (``neighbor_graph``) and the random projection forest
        are dropped, leaving only what is required for querying. This makes the
        index much smaller, which is useful before pickling it, but the index
        can no longer be updated.
        """
        import gc

        self.prepare()
        self.compressed = True

        if hasattr(self, "_rp_forest"):
            del self._rp_forest
        if hasattr(self, "_neighbor_graph"):
            del self._neighbor_graph

        gc.collect()
        return

    # How a query_sample adapts the index (see pynndescent.query_sample):
    # query-induced edges kept per point (0: none), the nearest data points of each
    # sample query offered them, and the neighbours of each sample query they
    # are drawn from; sample queries per query search tree leaf (0: no query
    # tree), the most data points a leaf lists, and how many of each sample
    # query's nearest data points leaves draw from; and whether a
    # quantization_dims projection is fitted to the queries as well as the data.
    _query_edges = 16
    _query_edge_pivots = 4
    _query_edge_candidates = 64
    _query_tree_leaf_size = 30
    _query_tree_entries = 32
    _query_tree_ranks = 10
    _query_pca = True

    # Quantized search: score candidates with integer dot products of the codes
    # and int8 query weights (pynndescent.integer_dot), and keep code rows in
    # whole, aligned cache lines (one line fewer per candidate).
    _sq_integer_query = True
    _sq_align_codes = True
    # Each feature's code range runs between these quantiles of the data (None:
    # its full min to max range), by code bits: sixteen 4-bit levels are too few
    # to spend on rare outliers. Setting _sq_clip_quantile overrides both.
    _sq_clip_quantiles = {8: None, 4: 0.003}

    def _set_query_sample(self, query_sample, query_neighbors):
        if hasattr(self, "_search_graph"):
            raise ValueError(
                "query_sample must be given before the search index is built: call "
                "prepare(query_sample=...) before the index is first queried"
            )
        if self._is_sparse:
            raise NotImplementedError("query_sample is not supported for sparse data")
        if self.quantization is not None and self.quantization not in SQ_MODES:
            raise NotImplementedError(
                f"query_sample is not supported with {self.quantization} quantization"
            )
        query_sample = _check_array(
            query_sample,
            allow_nan=(self.metric == "nan_euclidean"),
            dtype=np.float32,
            order="C",
        )
        if query_sample.shape[1] != self.dim:
            raise ValueError(
                f"query_sample must have {self.dim} features, "
                f"got {query_sample.shape[1]}"
            )
        if self._mips_max_norm is not None:
            query_sample, _ = _mips_pad_queries(query_sample, self.dim)
        if self._normalized_data:
            norms = np.linalg.norm(query_sample, axis=1, keepdims=True)
            query_sample = query_sample / np.where(norms > 0, norms, 1).astype(np.float32)
        if query_neighbors is None:
            query_neighbors = self._query_sample_neighbors(
                query_sample, self._query_edge_candidates
            )
        query_neighbors = np.asarray(query_neighbors)
        if query_neighbors.ndim != 2 or query_neighbors.shape[0] != query_sample.shape[0]:
            raise ValueError(
                "query_neighbors must be a 2-D array with a row for each sample query"
            )
        if not np.issubdtype(query_neighbors.dtype, np.integer):
            raise ValueError("query_neighbors must hold integer indices")
        if query_neighbors.size and query_neighbors.max() >= self._raw_data.shape[0]:
            raise ValueError("query_neighbors holds indices beyond the indexed data")
        self._query_sample = np.ascontiguousarray(query_sample, dtype=np.float32)
        self._query_neighbors = np.ascontiguousarray(query_neighbors, dtype=np.int32)

    def _query_sample_neighbors(self, query_sample, k):
        """Approximate nearest neighbours of the sample queries, found with a
        temporary copy of the index prepared without them."""
        helper = NNDescent.__new__(NNDescent)
        helper.__dict__.update(self.__dict__)
        # Exact distances and a parallel batch search, sharing no state that
        # preparing modifies with this index.
        helper.quantization = None
        helper.quantization_dims = None
        helper.rerank_precision = "float32"
        helper.compressed = False
        helper.parallel_batch_queries = True
        helper.verbose = False
        helper.rng_state = self.rng_state.copy()
        helper.search_rng_state = self.search_rng_state.copy()
        helper.prepare()
        # The sample is already in the indexed data's form (normalized or padded).
        return helper._query(
            query_sample,
            min(k, self._raw_data.shape[0]),
            0.1,
            None,
            None,
            None,
            False,
            False,
        )

    def _check_query_aware_sq4(self, query_sample):
        if (
            self.metric != "mips"
            or self.quantization != "sq4"
            or self.quantization_dims is not None
            or query_sample is None
        ):
            raise ValueError(
                "query_aware_sq4 requires metric='mips', quantization='sq4', "
                "query_sample and no quantization_dims"
            )
        sample = _check_array(query_sample, dtype=np.float32, order="C")
        if sample.shape[1] != self.dim:
            raise ValueError(f"query_sample must have {self.dim} features")
        return sample

    def prepare(
        self, compile_search=False, query_sample=None, query_neighbors=None, *,
        query_aware_sq4=False,
    ):
        """Prepare the index for querying.

        Builds the search tree (a graph-informed "hub" tree, built in parallel)
        and the search graph (the k-NN graph diversified, symmetrised and
        degree pruned), reorders the data to match the tree, and sets up the
        search function. This is done automatically by the first ``query``, but
        can be called explicitly to control when the cost is paid.

        Parameters
        ----------
        compile_search: bool (optional, default=False)
            By default, dense float32 indexes with euclidean, cosine or dot
            metrics use a search function that is compiled once and cached on
            disk, so preparing the index compiles nothing (the first use after
            installation populates the cache). If True, compile a search
            function specialised to this index instead, as earlier versions did;
            queries are no faster, but compiling takes a second or more every
            time an index is prepared. Other metrics and data types always use a
            compiled, specialised search function. The choice is kept when the
            index is pickled.

        query_sample: array of shape (n_samples, n_features) (optional, default=None)
            Example queries, drawn from the distribution of the queries the
            index will answer. This matters most when that distribution differs
            from the data's (text queries against image embeddings, say):
            the search graph gains edges among each sample query's nearest data
            points, and searches start from a random projection tree built over
            the sample queries, whose leaves list their nearest data points.
            With ``quantization_dims``, the projection is also fitted to the
            queries as well as the data. Searches of queries like the sample
            reach a given recall with less work; a few tens of thousands of
            sample queries or more work best. Only dense data, and no
            quantization or SQ8, SQ4 or rotated SQ4, are supported. The sample
            must be given before the search index is built, that is before
            the index is first queried or prepared.

        query_neighbors: array of shape (n_samples, n_query_neighbors) (optional, default=None)
            The indices, nearest first, of each sample query's nearest
            neighbours in the indexed data (as ``query`` would return them;
            negative values are ignored); 64 or more are best. If None, they are
            found with a search of the index prepared without the sample, which
            adds that preparation and search to the cost of this one.

        query_aware_sq4: bool (optional, default=False)
            For a ``metric="mips"`` index using unprojected ``quantization="sq4"``,
            use the sample to adjust code rounding for inner products. If
            ``query_neighbors`` is omitted in this mode, fit the codes alone,
            without adapting the graph or tree.
        """
        compile_search = bool(compile_search)
        if query_aware_sq4:
            if hasattr(self, "_search_graph"):
                raise ValueError("query_aware_sq4 must be set before the search index is built")
            sample = self._check_query_aware_sq4(query_sample)
            if query_neighbors is not None:
                self._set_query_sample(sample, query_neighbors)
            self._sq_moments = query_moments(sample)
            self._query_sample_used = True
        elif query_sample is not None:
            self._set_query_sample(query_sample, query_neighbors)
        elif query_neighbors is not None:
            raise ValueError("query_neighbors requires query_sample")
        if (
            hasattr(self, "_search_function")
            and getattr(self, "_compile_search", False) != compile_search
        ):
            # Rebuild the search function with the requested approach
            del self._search_function
        self._compile_search = compile_search

        if self.quantization is not None and self.quantization not in SQ_MODES:
            if self.quantization == "binary":
                # Quantize data to binary and set bit-based distance functions
                self._quantized_data = np.packbits(
                    (self._raw_data > 0).astype(np.uint8), axis=1
                )
                if self.metric in pynnd_dist.quantized_distances["binary"]:
                    self._quantized_distance_func = pynnd_dist.quantized_distances[
                        "binary"
                    ][self.metric]
                    self._is_proxy_distance = True
                    self._true_distance_func = self._distance_func
                else:
                    raise ValueError(
                        f"Not binary quantization version of {self.metric}"
                    )
            elif self.quantization == "uint8":
                # Quantize data to uint8 and set uint8-based distance functions
                current_random_state = check_random_state(self.random_state)
                sample_data = self._raw_data[
                    current_random_state.choice(
                        self._raw_data.shape[0],
                        min(10000, self._raw_data.shape[0]),
                        replace=False,
                    )
                ].ravel()
                if len(np.unique(sample_data)) <= 256:
                    self._quantized_values = np.unique(sample_data).astype(np.float32)
                else:
                    self._quantized_values = np.quantile(
                        sample_data, np.linspace(0, 1, 256)
                    ).astype(np.float32)
                self._quantized_data = np.searchsorted(
                    self._quantized_values, self._raw_data
                ).astype(np.uint8, order="C")
                if self.metric in pynnd_dist.quantized_distances["uint8"]:
                    self._quantized_distance_func_base = pynnd_dist.quantized_distances[
                        "uint8"
                    ][self.metric]
                    quantized_vals = self._quantized_values
                    quantized_dist = self._quantized_distance_func_base

                    @numba.njit(fastmath=True)
                    def quantized_distance_func_closure(a, b):
                        return quantized_dist(a, b, quantized_vals)

                    self._quantized_distance_func = quantized_distance_func_closure
                    self._is_proxy_distance = True
                    self._true_distance_func = self._distance_func
                else:
                    raise ValueError(f"Not uint8 quantization version of {self.metric}")
            elif self.quantization == "uint4":
                # Quantize data to uint4 and set uint4-based distance functions
                current_random_state = check_random_state(self.random_state)
                sample_data = self._raw_data[
                    current_random_state.choice(
                        self._raw_data.shape[0],
                        min(10000, self._raw_data.shape[0]),
                        replace=False,
                    )
                ].ravel()
                self._quantized_values = np.quantile(
                    sample_data, np.linspace(0, 1, 16)
                ).astype(np.float32)
                quantized_data_8bit = np.searchsorted(
                    self._quantized_values, self._raw_data
                ).astype(np.uint8, order="C")
                # Pack two uint4 into one uint8
                self._quantized_data = (
                    (quantized_data_8bit[:, ::2] << 4) | (quantized_data_8bit[:, 1::2])
                ).astype(np.uint8, order="C")
                if self.metric in pynnd_dist.quantized_distances["uint4"]:
                    self._quantized_distance_func_base = pynnd_dist.quantized_distances[
                        "uint4"
                    ][self.metric]
                    quantized_vals = self._quantized_values
                    quantized_dist = self._quantized_distance_func_base

                    @numba.njit(fastmath=True)
                    def quantized_distance_func_closure(a, b):
                        return quantized_dist(a, b, quantized_vals)

                    self._quantized_distance_func = quantized_distance_func_closure
                    self._is_proxy_distance = True
                    self._true_distance_func = self._distance_func
                else:
                    raise ValueError(f"Not uint4 quantization version of {self.metric}")
            elif self.quantization == "int8":
                if self._is_sparse:
                    raise ValueError("int8 quantization requires dense input data")
                if self.metric not in pynnd_dist.quantized_distances["int8"]:
                    raise ValueError(
                        "int8 quantization only supports cosine, direct_cosine, and dot metrics"
                    )

                self._quantized_data = _quantize_int8_rows(self._raw_data)
                self._quantized_inv_norms = _int8_code_inv_norms(self._quantized_data)
                self._quantized_distance_func = pynnd_dist.quantized_distances["int8"][
                    self.metric
                ]
                self._is_proxy_distance = True
                self._true_distance_func = self._distance_func
            else:
                raise ValueError(f"Unrecognized quantization type {self.quantization}")

        if not hasattr(self, "_search_graph"):
            self._init_search_graph()

        if not hasattr(self, "_search_function"):
            if self._is_sparse:
                self._init_sparse_search_function()
            else:
                self._init_search_function()
        return

    def _ones_for_queries(self, n_queries):
        ones = getattr(self, "_query_ones", None)
        if ones is None or ones.shape[0] < n_queries:
            ones = np.ones(max(n_queries, 1), dtype=np.float32)
            self._query_ones = ones
        return ones[:n_queries]

    def _build_fast_query_plan(self):
        """Per-index decisions for the plain dense query path, made once.

        Called whenever the search function is (re)built, by
        _init_search_function (from prepare(), and when pickling or
        unpickling). Stores and returns ``self._fast_plan``: None when query()
        must take the general path, or
        ``(is_sparse, search_function, finish, search_normalizes, n_features,
        ones_1)``.
        ``finish`` is the compiled entry point of the finisher for this index's
        exact argument types (the query workspace and _vertex_order), skipping
        per-call type resolution; it is only ever called with those arrays.
        """
        search_function = self._search_function
        usable = (
            self.metric not in ("bit_hamming", "bit_jaccard", "nan_euclidean")
            and self.quantization is None
            and not self._is_proxy_distance
            and not self.parallel_batch_queries
        )
        finisher = self._query_finisher() if usable else None
        fast = None
        if finisher is not None:
            heap_indices, heap_distances, _ = make_heap(1, 1)
            finisher(heap_indices, heap_distances, self._vertex_order)  # compile
            finish = finisher
            try:
                key = (
                    numba.typeof(heap_indices),
                    numba.typeof(heap_distances),
                    numba.typeof(self._vertex_order),
                )
                finish = finisher.overloads[key].entry_point
            except (AttributeError, KeyError, TypeError):
                finish = finisher
            fast = (
                bool(self._is_sparse),
                search_function,
                finish,
                bool(self._uses_normalized_data()),
                int(self._raw_data.shape[1]),
                np.ones(1, dtype=np.float32),
            )
        self._fast_plan = fast
        return fast

    def _query_finisher(self):
        """Compiled function that sorts, maps and corrects dense query results in
        one call, or None if this index's distance correction has no fused form."""
        finisher = getattr(self, "_query_finisher_fn", False)
        if finisher is False:
            correction = self._distance_correction
            if correction is None:
                finisher = finish_query_no_correction
            elif correction is np.sqrt:
                finisher = finish_query_sqrt
            elif correction is pynnd_dist.correct_alternative_cosine:
                finisher = finish_query_alternative_cosine
            elif (
                correction is pynnd_dist.correct_alternative_jaccard
                or correction is sparse.correct_alternative_jaccard
            ):
                # Same formula (1 - 2**-d) as correct_alternative_cosine
                finisher = finish_query_alternative_cosine
            elif correction is pynnd_dist.correct_alternative_hellinger:
                finisher = finish_query_alternative_hellinger
            elif correction is sparse.sparse_correct_alternative_cosine:
                finisher = sparse.finish_query_sparse_alternative_cosine
            elif correction is sparse.sparse_correct_alternative_hellinger:
                finisher = sparse.finish_query_sparse_alternative_hellinger
            else:
                finisher = None
            self._query_finisher_fn = finisher
        return finisher

    def _init_sq_search_function(self):
        """Fit the scalar quantizer (once) and bind the cached quantized search."""
        data = self._raw_data
        kernel = select_kernel(self._distance_func, data)
        if (
            self._is_sparse
            or not self.tree_init
            or kernel not in (KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT)
        ):
            raise ValueError(
                f"{self.quantization} quantization supports dense float32 data with "
                "euclidean, cosine, dot or mips metrics and tree initialisation"
            )
        mips = self._mips_max_norm is not None
        if mips:
            kernel = KERNEL_MIPS
        bits = 8 if self.quantization == "sq8" else 4
        if not hasattr(self, "_sq_codes"):
            # The data has already been reordered to match the search tree. For
            # mips only the original features are coded: queries never weight
            # the appended one (see quantized_search).
            encoded = data[:, :-1] if mips else data
            query_pca_sample = getattr(self, "_query_pca_sample", None)
            if mips and query_pca_sample is not None:
                query_pca_sample = query_pca_sample[:, :-1]
            self._sq_projection = None
            dims = getattr(self, "quantization_dims", None)
            if dims is not None:
                # Search over codes of the top principal components only;
                # reranking still uses every feature.
                self._sq_projection = fit_pca_projection(
                    encoded,
                    dims,
                    random_state=int(self.rng_state[0]) & 0x7FFFFFFF,
                    extra=query_pca_sample,
                )
                if self._sq_projection is not None:
                    encoded = project_rows(encoded, *self._sq_projection)
            clip = getattr(self, "_sq_clip_quantile", self._sq_clip_quantiles[bits])
            seed = int(self.rng_state[0]) & 0x7FFFFFFF
            if self.quantization == "sq4_rotated":
                self._sq_rotation = rotation_weights(encoded.shape[1], seed)
                self._sq_offsets, self._sq_scales, self._sq_codes = encode_rotated_sq4(
                    encoded, self._sq_rotation, clip
                )
            else:
                self._sq_offsets, self._sq_scales = fit_scalar_quantizer(
                    encoded, bits, clip_quantile=clip, random_state=seed
                )
                self._sq_codes = sq_encode(encoded, self._sq_offsets, self._sq_scales, bits)
                moments = self.__dict__.pop("_sq_moments", None)
                if moments is not None:
                    adjust_sq4(encoded, self._sq_codes, self._sq_offsets, self._sq_scales, *moments)
            del encoded
            self.__dict__.pop("_query_pca_sample", None)
        integer_query = (
            bool(getattr(self, "_sq_integer_query", False))
            and self._sq_codes.shape[1] <= MAX_CODE_BYTES
        )
        self._sq_kernel = "float"
        if integer_query:
            self._sq_kernel = "vnni" if TARGET_HAS_VNNI else "integer"
        if integer_query or getattr(self, "_sq_align_codes", False):
            self._sq_codes = aligned_padded_codes(self._sq_codes)
        projection = getattr(self, "_sq_projection", None)
        projection_mean, projection8, projection_scale = (
            projection if projection is not None else (None, None, None)
        )
        rerank16 = None
        rerank_scale = 1.0
        if getattr(self, "rerank_precision", "float32") == "float16":
            if not hasattr(self, "_sq_rerank16"):
                self._sq_rerank16, self._sq_rerank_scale = encode_float16(data)
            rerank16 = self._sq_rerank16
            rerank_scale = self._sq_rerank_scale

        angular = self.metric in ("cosine", "direct_cosine", "dot")
        # mips distances are squared euclidean ones on the augmented data
        min_distance = self._min_distance if kernel != KERNEL_ALT_DOT else 0.0
        self._search_function = make_quantized_search_function(
            self._sq_codes,
            data,
            self._sq_offsets,
            self._sq_scales,
            self._search_graph.indptr,
            self._search_graph.indices,
            self._search_forest,
            self.search_tree_leaf_budget,
            self.n_neighbors,
            min_distance,
            angular,
            angular,
            kernel,
            bits,
            prefetch_lines=getattr(self, "_prefetch_lines", None),
            adjacency_lines=getattr(self, "_adjacency_lines", None),
            rerank16=rerank16,
            rerank_scale=rerank_scale,
            projection8=projection8,
            projection_scale=projection_scale,
            projection_mean=projection_mean,
            integer_query=integer_query,
            vertex_order=self._vertex_order,
            mips_norm2=float(self._mips_max_norm) ** 2 if mips else 0.0,
            route_centroids=getattr(self, "_route_centroids", None),
            route_bias=getattr(self, "_route_bias", None),
            graph_layout=getattr(self, "_graph_layout", "padded"),
            code_statistics=getattr(self, "_sq_code_statistics", None),
            rotation=getattr(self, "_sq_rotation", None),
            parallel=self.parallel_batch_queries,
        )
        self._uses_cached_search = True
        # See _init_cached_search_function
        self._visited = parallel_visited(
            data.shape[0], numba.get_num_threads() if self.parallel_batch_queries else 1
        )
        self._deheap_function = deheap_sort_serial
        self._fast_plan = None
        # Per-index decisions for _sq_query, made once: the search function, the
        # number of features, whether pre_normalized queries are allowed, and the
        # distance correction (None when the search's distances need none).
        self._sq_plan = (
            self._search_function,
            int(data.shape[1]),
            bool(self._uses_normalized_data()),
            self._sq_distance_correction(),
        )

    def _sq_distance_correction(self):
        """The correction for sorted quantized-search distances: a compiled
        function bound to the search's result type (skipping per-call type
        resolution), the index's own correction if it has no compiled form, or
        None when the distances need no correction."""
        correction = self._distance_correction
        if correction is None:
            return None
        if correction is np.sqrt:
            corrector = correct_sorted_sqrt
        elif (
            correction is pynnd_dist.correct_alternative_cosine
            or correction is pynnd_dist.correct_alternative_jaccard
        ):
            # Same formula (1 - 2**-d) as correct_alternative_cosine
            corrector = correct_sorted_alternative_cosine
        elif correction is pynnd_dist.correct_alternative_hellinger:
            corrector = correct_sorted_alternative_hellinger
        else:
            return correction
        sample = np.zeros((1, 1), dtype=np.float32)
        corrector(sample)  # compile
        try:
            return corrector.overloads[(numba.typeof(sample),)].entry_point
        except (AttributeError, KeyError, TypeError):
            return corrector

    def _sq_query(
        self,
        query_data,
        k,
        epsilon,
        proxy_beam_size,
        candidate_width,
        rerank_width,
        return_distances,
        pre_normalized,
        expansion_budget=None,
        keep_approximate=-1,
    ):
        search, n_features, normalizes, correct = self._sq_plan
        if pre_normalized and not normalizes:
            raise ValueError(
                "pre_normalized is only supported for dense cosine, direct_cosine "
                "and dot"
            )
        if candidate_width is None:
            candidate_width = proxy_beam_size * k if proxy_beam_size is not None else 2 * k
        candidate_width = _check_count("candidate_width", candidate_width, k)
        budget = 0 if expansion_budget is None else _check_count("expansion_budget", expansion_budget)
        if rerank_width is None or rerank_width == candidate_width:
            rerank_width = 0  # all candidates
        elif not k <= rerank_width <= candidate_width:
            raise ValueError(
                f"with {self.quantization} quantization rerank_width must be between k "
                "and candidate_width"
            )

        # The search only reads the queries, so they need no copy.
        query_data = np.ascontiguousarray(query_data, dtype=np.float32)
        if query_data.ndim != 2 or query_data.shape[1] != n_features:
            raise ValueError(
                "query_data must be a 2-D array with "
                f"{n_features} features, got shape {query_data.shape}"
            )
        indices, dists = search(
            query_data,
            k,
            candidate_width,
            epsilon,
            (rerank_width, budget, keep_approximate),
            self._visited,
            pre_normalized,
            self.search_rng_state,
        )
        if not return_distances:
            return indices
        if correct is not None:
            dists = correct(dists)
            # The angular correction maps even infinity to 1. A short
            # shortlist must still have infinite distance for missing IDs.
            if budget and normalizes:
                dists[indices < 0] = np.inf
        return indices, dists

    def query(
        self,
        query_data,
        k=10,
        epsilon=0.1,
        proxy_beam_size=None,
        candidate_width=None,
        rerank_width=None,
        return_distances=True,
        pre_normalized=False,
        *,
        expansion_budget=None,
    ):
        """Query the training graph_data for the k nearest neighbors

        Parameters
        ----------
        query_data: array-like of shape (n_queries, n_features)
            The points to query; dense queries must have the same number of
            features as the indexed data.

        k: integer (default = 10)
            The number of nearest neighbors to return

        epsilon: float (optional, default=0.1)
            When searching for nearest neighbors of a query point this values
            controls the trade-off between accuracy and search cost. Larger values
            produce more accurate nearest neighbor results at larger computational
            cost for the search. Values should be in the range 0.0 to 0.5, but
            should probably not exceed 0.3 without good reason (``mips``
            indexes need much smaller values; see the class documentation).

        proxy_beam_size: int or None (optional, default=None)
            Backward-compatible multiplier for the proxy candidate width.
            Ignored when ``candidate_width`` is supplied.

        candidate_width: int or None (optional, default=None)
            Absolute number of proxy candidates retained before exact reranking.
            Only applies to proxy and quantized searches and must be at least
            ``k``. Defaults to ``proxy_beam_size * k`` if ``proxy_beam_size`` is
            given, otherwise ``int(1.66 * k)`` for int8 quantization, ``2 * k``
            for SQ8, SQ4 or rotated SQ4 and ``4 * k`` for other proxy searches.

        rerank_width: int or None (optional, default=None)
            Number of proxy finalists to score with the exact distance. Defaults
            to all proxy candidates. Set to zero to return proxy-ranked results
            without retaining the cost of exact reranking (not available with
            SQ8, SQ4 or rotated SQ4, which need ``k <= rerank_width``). For
            ``proxy_inner_product`` these results are ranked, and their distances
            given, by ``-log2(<q, y> / (|q| * max |y|))``.

        return_distances: bool (optional, default=True)
            When False, return only neighbor IDs and skip final distance
            correction and copying. This is useful for ID-only consumers.

        pre_normalized: bool (optional, default=False)
            For ``cosine``, ``direct_cosine`` and ``dot`` on dense data, state
            that each query row is already unit-normalized. This skips query and
            search tree normalization. Callers are responsible for preserving the
            unit-norm invariant; other metrics reject this option.

        expansion_budget: positive int or None (optional, default=None)
            For SQ8, SQ4 and rotated SQ4, limit how many graph vertices are
            expanded per query. This replaces epsilon stopping for this call.
            A small budget may leave missing IDs (-1) and distances (infinity).

        Returns
        -------
        indices, distances: array (n_query_points, k), array (n_query_points, k)
            The first array, ``indices``, provides the indices of the graph_data
            points in the training set that are the nearest neighbors of
            each query point. Thus ``indices[i, j]`` is the index into the
            training graph_data of the jth nearest neighbor of the ith query points.

            Similarly ``distances`` provides the distances to the neighbors
            of the query points such that ``distances[i, j]`` is the distance
            from the ith query point to its jth nearest neighbor in the
            training graph_data.

            If ``return_distances`` is False only ``indices`` is returned.
        """
        if self._mips_max_norm is not None:
            return self._mips_query(
                query_data,
                k,
                epsilon,
                proxy_beam_size,
                candidate_width,
                rerank_width,
                return_distances,
                pre_normalized,
                expansion_budget,
            )
        return self._query(
            query_data,
            k,
            epsilon,
            proxy_beam_size,
            candidate_width,
            rerank_width,
            return_distances,
            pre_normalized,
            expansion_budget,
        )

    def _mips_query(
        self,
        query_data,
        k,
        epsilon,
        proxy_beam_size,
        candidate_width,
        rerank_width,
        return_distances,
        pre_normalized,
        expansion_budget=None,
    ):
        """query() for metric='mips': searches with zero-padded queries and
        returns negative inner products as distances."""
        if pre_normalized:
            raise ValueError(
                "pre_normalized is only supported for dense cosine, direct_cosine "
                "and dot"
            )
        query_data, query_squared_norms = _mips_pad_queries(query_data, self.dim)
        result = self._query(
            query_data,
            k,
            epsilon,
            proxy_beam_size,
            candidate_width,
            rerank_width,
            return_distances,
            False,
            expansion_budget,
        )
        if not return_distances:
            return result
        indices, dists = result
        # |q' - x'|**2 = |q|**2 + M**2 - 2 <q, x>
        dists = np.float32(0.5) * (
            dists - query_squared_norms[:, None] - self._mips_max_norm**2
        )
        return indices, dists

    def _query(
        self,
        query_data,
        k,
        epsilon,
        proxy_beam_size,
        candidate_width,
        rerank_width,
        return_distances,
        pre_normalized,
        expansion_budget=None,
    ):
        """query() on the indexed data as stored (see query for the parameters)."""
        k = _check_count("k", k)
        if not hasattr(self, "_search_graph") or not hasattr(self, "_search_function"):
            self.prepare()

        if self.quantization in SQ_MODES:
            return self._sq_query(
                query_data,
                k,
                epsilon,
                proxy_beam_size,
                candidate_width,
                rerank_width,
                return_distances,
                pre_normalized,
                expansion_budget,
            )

        if expansion_budget is not None:
            raise ValueError("expansion_budget requires SQ4 or SQ8 search")

        # Fast path for plain dense and sparse queries; every per-index decision
        # (including whether the index is sparse) is made once, in the plan.
        if proxy_beam_size is None and candidate_width is None and rerank_width is None:
            fast = getattr(self, "_fast_plan", None)
            if fast is not None:
                is_sparse, search_function, finish, normalizes, n_features, ones_1 = fast
                if pre_normalized and (is_sparse or not normalizes):
                    raise ValueError(
                        "pre_normalized is only supported for dense cosine, direct_cosine "
                        "and dot"
                    )
                if is_sparse:
                    # CSR input with float32, finite data can be used directly;
                    # anything else is converted and validated as before.
                    if not (
                        (isspmatrix_csr(query_data) or isinstance(query_data, csr_array))
                        and query_data.dtype == np.float32
                        and np.isfinite(query_data.data).all()
                    ):
                        query_data = check_array(
                            query_data, accept_sparse="csr", dtype=np.float32
                        )
                        if not isspmatrix_csr(query_data) and not isinstance(
                            query_data, csr_array
                        ):
                            query_data = csr_array(query_data, dtype=np.float32)
                    if query_data.shape[1] != n_features:
                        raise ValueError(f"query_data must have {n_features} features")
                    query_data = _canonicalize_sparse_data(query_data)
                    indices, dists, _ = search_function(
                        query_data.indices,
                        query_data.indptr,
                        query_data.data,
                        k,
                        epsilon,
                        self._visited,
                        self.search_rng_state,
                    )
                else:
                    query_data = np.asarray(query_data).astype(
                        self._input_dtype, order="C"
                    )
                    if query_data.ndim != 2 or query_data.shape[1] != n_features:
                        raise ValueError(
                            "query_data must be a 2-D array with "
                            f"{n_features} features, got shape {query_data.shape}"
                        )
                    n_queries = query_data.shape[0]
                    workspace = getattr(self, "_query_workspace", None)
                    if workspace is None or workspace[0].shape != (n_queries, k):
                        workspace = make_heap(n_queries, k)
                        self._query_workspace = workspace
                    indices, dists, _ = search_function(
                        query_data,
                        query_data,
                        ones_1 if n_queries == 1 else self._ones_for_queries(n_queries),
                        workspace,
                        k,
                        epsilon,
                        self._visited,
                        # The search normalises the query itself unless the
                        # caller says it already is (metrics without normalised
                        # data neither normalise queries nor read this flag).
                        pre_normalized,
                        self.search_rng_state,
                    )
                indices, dists = finish(indices, dists, self._vertex_order)
                if not return_distances:
                    return indices
                return indices, dists

        normalized_data = self._uses_normalized_data()
        if pre_normalized and (self._is_sparse or not normalized_data):
            raise ValueError(
                "pre_normalized is only supported for dense cosine, direct_cosine "
                "and dot"
            )

        if self._is_proxy_distance:
            if candidate_width is None:
                if proxy_beam_size is not None:
                    search_k = proxy_beam_size * k
                elif self.quantization == "int8":
                    search_k = int(1.66 * k)
                else:
                    search_k = 4 * k
            else:
                search_k = candidate_width
                if search_k < k:
                    raise ValueError("candidate_width must be at least k")

            if rerank_width is None:
                effective_rerank_width = search_k
            else:
                effective_rerank_width = rerank_width
                if effective_rerank_width < 0 or effective_rerank_width > search_k:
                    raise ValueError(
                        "rerank_width must be between zero and candidate_width"
                    )
                if 0 < effective_rerank_width < k:
                    raise ValueError("rerank_width must be zero or at least k")
        else:
            search_k = k

        if not self._is_sparse:
            # Standard case
            if self._input_dtype == np.uint8:
                query_data = np.asarray(query_data).astype(np.uint8, order="C")
            else:
                query_data = np.asarray(query_data).astype(np.float32, order="C")
            if query_data.ndim != 2 or query_data.shape[1] != self._raw_data.shape[1]:
                raise ValueError(
                    "query_data must be a 2-D array with "
                    f"{self._raw_data.shape[1]} features, got shape "
                    f"{query_data.shape}"
                )

            # On the plain dense path the compiled search normalises each query
            # itself; quantised and proxy-distance searches need normalised
            # query data here.
            plain_dense = self.quantization is None and not self._is_proxy_distance
            search_normalizes = normalized_data and not pre_normalized and plain_dense
            if normalized_data and not pre_normalized and not search_normalizes:
                query_data = l2_normalize_rows(query_data)

            if self.quantization is not None:
                epsilon += 1e-32  # ensure epsilon > 0 for quantized searches
                if self.quantization == "binary":
                    proxy_query_data = np.packbits(
                        (query_data > 0).astype(np.uint8), axis=1
                    )
                elif self.quantization == "uint8" or self.quantization == "uint4":
                    proxy_query_data = query_data
                elif self.quantization == "int8":
                    proxy_query_data = _quantize_int8_rows(query_data)
                    query_inv_norms = _int8_code_inv_norms(proxy_query_data)
                else:
                    raise ValueError(
                        f"Unrecognized quantization type {self.quantization}"
                    )
            else:
                proxy_query_data = query_data

            if self.metric == "proxy_inner_product":
                query_scale = (
                    np.sqrt(np.sum(query_data * query_data, axis=1))
                    * self._max_data_norm
                )
                query_inv_norms = np.divide(
                    np.float32(1.0),
                    query_scale,
                    out=np.zeros_like(query_scale),
                    where=query_scale > 0,
                )
            elif self.quantization != "int8":
                # Only int8 and proxy_inner_product searches read these; reuse ones.
                query_inv_norms = self._ones_for_queries(query_data.shape[0])

            workspace_shape = (query_data.shape[0], search_k)
            if (
                not hasattr(self, "_query_workspace")
                or self._query_workspace[0].shape != workspace_shape
            ):
                self._query_workspace = make_heap(*workspace_shape)

            tree_query_data = (
                _nan_impute_with_means(query_data, self._nan_col_means)
                if self.metric == "nan_euclidean"
                else query_data
            )

            indices, dists, _ = self._search_function(
                proxy_query_data,
                tree_query_data,
                query_inv_norms,
                self._query_workspace,
                search_k,
                epsilon,
                self._visited,
                # query_is_normalized: whether the query arrays passed here are
                # already unit length. That is the caller's pre_normalized,
                # or -- on quantised and proxy-distance paths, which normalise
                # query_data in Python above -- normalized_data. It cannot be
                # pre_normalized alone: there the search would renormalise its
                # query_points, which are the proxy codes (e.g. packed bits for
                # binary quantisation), not the float query.
                pre_normalized or (normalized_data and not search_normalizes),
                self.search_rng_state,
            )
            if plain_dense and not self.parallel_batch_queries:
                finisher = self._query_finisher()
                if finisher is not None:
                    indices, dists = finisher(indices, dists, self._vertex_order)
                    if not return_distances:
                        return indices
                    return indices, dists
        else:
            # Sparse case
            query_data = check_array(query_data, accept_sparse="csr", dtype=np.float32)
            if not isspmatrix_csr(query_data) and not isinstance(query_data, csr_array):
                query_data = csr_array(query_data, dtype=np.float32)
            if query_data.shape[1] != self.dim:
                raise ValueError(f"query_data must have {self.dim} features")
            query_data = _canonicalize_sparse_data(query_data)

            indices, dists, _ = self._search_function(
                query_data.indices,
                query_data.indptr,
                query_data.data,
                search_k,
                epsilon,
                self._visited,
                self.search_rng_state,
            )

        indices, dists = self._deheap_function(indices, dists)

        reranked = False
        if self._is_proxy_distance:
            if effective_rerank_width > 0:
                reranked = True
                indices, dists = rerank(
                    indices[:, :effective_rerank_width],
                    query_data,
                    self._raw_data,
                    self._true_distance_func,
                    k,
                    self._deheap_function,
                )
            else:
                indices = indices[:, :k]
                dists = dists[:, :k]

        # An unfilled heap entry must not select the last vertex.
        indices = np.where(indices < 0, -1, self._vertex_order[indices])

        if not return_distances:
            return indices

        if self._distance_correction is not None:
            dists = self._distance_correction(dists)
        elif not self._is_sparse and not reranked:
            # Dense searches return views into the reused query workspace; copy
            # so results survive later queries.
            dists = dists.copy()

        return indices, dists

    def query_indices_unordered(
        self, query_data, k=10, epsilon=0.1, *, candidate_width=None,
        keep_approximate=0, expansion_budget=None, pre_normalized=False,
    ):
        """Return a set of k IDs per query without ordering them by distance.

        For dense SQ indexes with FP16 reranking, accept the best
        ``keep_approximate`` code matches (0 through k) and select the rest
        using FP16 scores. A positive value can change membership. If the
        shortlist fits in k slots no FP16 rows are read. Missing IDs are -1.
        MIPS supports full selection or skipping it when the width is k.
        See :meth:`query` for the remaining arguments.
        """
        k = _check_count("k", k)
        keep = _check_count("keep_approximate", keep_approximate, 0)
        if keep > k:
            raise ValueError("keep_approximate must be at most k")
        if self.quantization not in SQ_MODES or self.rerank_precision != "float16":
            raise ValueError("unordered selection requires SQ4 or SQ8 with FP16 reranking")
        if self._mips_max_norm is not None:
            if keep:
                raise ValueError("partial FP16 selection is unavailable for mips")
            query_data, _ = _mips_pad_queries(query_data, self.dim)
        if not hasattr(self, "_search_function"):
            self.prepare()
        return self._sq_query(
            query_data, k, epsilon, None, candidate_width, None, False,
            pre_normalized, expansion_budget, keep,
        )

    def query_indices(
        self,
        query_data,
        k=10,
        epsilon=0.1,
        proxy_beam_size=None,
        candidate_width=None,
        rerank_width=None,
        pre_normalized=False,
        *,
        expansion_budget=None,
    ):
        """Query for the k nearest neighbors, returning only their indices.

        Equivalent to ``query(..., return_distances=False)``; see ``query`` for
        the parameters.

        Returns
        -------
        indices: array of shape (n_queries, k)
            The indices of the nearest neighbors of each query point.
        """
        if self._mips_max_norm is not None:
            return self._mips_query(
                query_data,
                k,
                epsilon,
                proxy_beam_size,
                candidate_width,
                rerank_width,
                False,
                pre_normalized,
                expansion_budget,
            )
        return self._query(
            query_data,
            k,
            epsilon,
            proxy_beam_size,
            candidate_width,
            rerank_width,
            False,
            pre_normalized,
            expansion_budget,
        )

    def update(
        self,
        xs_fresh=None,
        xs_updated=None,
        updated_indices=None,
        query_sample=None,
        query_neighbors=None,
        *,
        query_aware_sq4=False,
    ):
        """
        Updates the index with a) fresh data (that is appended to
        the existing data), and b) data that was only updated (but should not be appended
        to the existing data).

        Not applicable to sparse data yet.

        Parameters
        ----------
        xs_fresh: np.ndarray (optional, default=None)
            2D array of the shape (n_fresh, dim) where dim is the dimension
            of the data from which we built self.

        xs_updated: np.ndarray (optional, default=None)
            2D array of the shape (n_updates, dim) where dim is the dimension
            of the data from which we built self.

        updated_indices: array-like of size n_updates (optional, default=None)
            Something that is convertable to list of ints.
            If self is currently built from xs, then xs[update_indices[i]]
            will be replaced by xs_updated[i].

        query_sample: array of shape (n_samples, n_features) (optional, default=None)
            Example queries to prepare the updated index for, as in ``prepare``.
            The sample given to an earlier ``prepare`` is not kept, so if the
            index was prepared with one, pass it (or a new one) again here to
            keep the adaptation; otherwise the updated index is prepared
            without it, with a warning.

        query_neighbors: array of shape (n_samples, n_query_neighbors) (optional, default=None)
            The indices of each sample query's nearest neighbours in the
            updated data (the original data followed by ``xs_fresh``), as in
            ``prepare``. If None they are found with a search of the index
            unless only fitting query-aware codes.

        query_aware_sq4: bool (optional, default=False)
            Fit SQ4 rounding to the supplied MIPS queries, as in ``prepare``.
            Supply both the flag and a new sample to refit on update.

        Returns
        -------
            None
        """
        if query_aware_sq4:
            self._check_query_aware_sq4(query_sample)
        error_sparse_to_do = NotImplementedError("Sparse update not complete yet")
        if self._is_sparse:
            raise error_sparse_to_do
        if not hasattr(self, "_neighbor_graph"):
            raise ValueError("Cannot update a compressed index without a neighbor graph")
        if query_neighbors is not None and query_sample is None:
            raise ValueError("query_neighbors requires query_sample")
        current_random_state = check_random_state(self.random_state)
        rng_state = current_random_state.randint(INT32_MIN, INT32_MAX, 3).astype(
            np.int64
        )
        # input checks
        if xs_updated is not None:
            xs_updated = _check_array(
                xs_updated,
                allow_nan=(self.metric == "nan_euclidean"),
                dtype=self._input_dtype,
                order="C",
            )
            if xs_updated.shape[1] != self.dim:
                raise ValueError(f"xs_updated must have {self.dim} features")
            if self.metric == "dot":
                xs_updated = normalize(xs_updated, norm="l2", copy=True)
            if updated_indices is None:
                raise ValueError(
                    "If xs_updated are provided, updated_indices must also be provided!"
                )
            if self._is_sparse:
                raise error_sparse_to_do
            else:
                try:
                    updated_indices = list(map(int, updated_indices))
                except (TypeError, ValueError):
                    raise ValueError(
                        "Could not convert updated indices to list of int(s)."
                    )
                n1 = len(updated_indices)
                n2 = xs_updated.shape[0]
                if n1 != n2:
                    raise ValueError(
                        f"Number of updated indices ({n1}) must match "
                        f"number of rows of xs_updated ({n2})."
                    )
                if any(i < 0 or i >= self._raw_data.shape[0] for i in updated_indices):
                    raise ValueError("updated_indices must be valid data row indices")
        else:
            if updated_indices is not None:
                warn(
                    "xs_updated not provided, while update_indices provided. "
                    "They will be ignored."
                )
                updated_indices = None
        if updated_indices is None:
            # make an empty iterable instead
            xs_updated = []
            updated_indices = []
        if xs_fresh is None:
            if self._is_sparse:
                xs_fresh = csr_array(
                    ([], [], []),
                    shape=(0, self._raw_data.shape[1]),
                    dtype=self._input_dtype,
                )
            else:
                xs_fresh = np.zeros(
                    (0, self._raw_data.shape[1]), dtype=self._input_dtype
                )
        else:
            xs_fresh = _check_array(
                xs_fresh,
                allow_nan=(self.metric == "nan_euclidean"),
                dtype=self._input_dtype,
                order="C",
            )
            if xs_fresh.shape[1] != self.dim:
                raise ValueError(f"xs_fresh must have {self.dim} features")
            if self.metric == "dot":
                xs_fresh = normalize(xs_fresh, norm="l2", copy=True)
            if self._mips_max_norm is not None:
                xs_fresh = _mips_augment(xs_fresh, self._mips_max_norm)
        if self._mips_max_norm is not None and len(updated_indices) > 0:
            xs_updated = _mips_augment(xs_updated, self._mips_max_norm)
        # data preparation
        if hasattr(self, "_vertex_order"):
            original_order = np.argsort(self._vertex_order)
        else:
            original_order = np.ones(self._raw_data.shape[0], dtype=np.bool_)
        if self._is_sparse:
            self._raw_data = sparse_vstack([self._raw_data, xs_fresh])
            if updated_indices:
                # cannot be reached due to the check above,
                # but will leave this here as a marker
                raise error_sparse_to_do
        else:
            if self._uses_normalized_data() and xs_fresh.shape[0] > 0:
                xs_fresh = normalize(xs_fresh, norm="l2")
            self._raw_data = self._raw_data[original_order, :]
            for x_updated, i_fresh in zip(xs_updated, updated_indices):
                self._raw_data[i_fresh] = x_updated
            if self._uses_normalized_data() and len(updated_indices) > 0:
                self._raw_data[updated_indices] = normalize(
                    self._raw_data[updated_indices], norm="l2"
                )
            self._raw_data = np.ascontiguousarray(np.vstack([self._raw_data, xs_fresh]))
            if updated_indices:
                ns, ds = self._neighbor_graph
                n_examples, n_neighbors = ns.shape
                indices_set = set(updated_indices)  # for fast "is element" checks
                for i in range(n_examples):
                    # maybe update whole row
                    if i in indices_set:
                        ns[i] = -1
                        ds[i] = np.inf
                        continue
                    # maybe update some columns
                    for j in range(n_neighbors):
                        if ns[i, j] in indices_set:
                            ns[i, j] = -1
                            ds[i, j] = np.inf
        # update neighbors
        if self._is_sparse:
            raise error_sparse_to_do
        else:
            self.n_trees = self.n_trees_after_update
            if self.quantization == "binary":
                # prepare() searches bit trees over the packed codes, but the
                # forest here is built on the raw data (prepare() resets this)
                self._bit_trees = False
            leaf_array = self._build_init_forest(
                self._raw_data, self.n_trees, rng_state, current_random_state
            )
            # update() joins on float32 data only; drop the forest's codes
            self.__dict__.pop("_tree_codes", None)
            current_graph = make_heap(self._raw_data.shape[0], self._build_width)
            init_from_neighbor_graph(
                current_graph, self._neighbor_graph[0], self._neighbor_graph[1]
            )
            if self.tree_init == "leaders":
                leader_join.join_leaves(current_graph, leaf_array, numba.get_num_threads(),
                                        data=self._raw_data)
            else:
                init_rp_tree(self._raw_data, self._distance_func, current_graph, leaf_array,
                             n_threads=numba.get_num_threads())

            self._neighbor_graph = self._build_dense_graph(current_graph, leaf_array, False)

            # Remove search graph and search function
            # and rerun prepare if it was graph_data previously
            if (
                hasattr(self, "_search_graph")
                or hasattr(self, "_search_function")
                or hasattr(self, "_search_forest")
            ):
                if hasattr(self, "_search_graph"):
                    del self._search_graph

                if hasattr(self, "_search_forest"):
                    del self._search_forest

                if hasattr(self, "_search_function"):
                    del self._search_function
                for attribute in (
                    "_sq_codes",
                    "_sq_offsets",
                    "_sq_scales",
                    "_sq_rerank16",
                    "_sq_rerank_scale",
                    "_sq_projection",
                    "_sq_rotation",
                    "_sq_moments",
                    "_sq_workspace",
                ):
                    if hasattr(self, attribute):
                        delattr(self, attribute)

                if query_sample is None and getattr(self, "_query_sample_used", False):
                    warn(
                        "This index was prepared with a query_sample, which is not "
                        "kept; the updated index is prepared without it. Pass "
                        "query_sample to update() to keep the adaptation."
                    )
                self._query_sample_used = False
                self.prepare(
                    compile_search=getattr(self, "_compile_search", False),
                    query_sample=query_sample,
                    query_neighbors=query_neighbors,
                    query_aware_sq4=query_aware_sq4,
                )
            elif query_sample is not None:
                self.prepare(
                    query_sample=query_sample, query_neighbors=query_neighbors,
                    query_aware_sq4=query_aware_sq4,
                )


class PyNNDescentTransformer(TransformerMixin, BaseEstimator):
    """PyNNDescentTransformer for fast approximate nearest neighbor transformer.
    It uses the NNDescent algorithm, and is thus
    very flexible and supports a wide variety of distances, including
    non-metric distances. NNDescent also scales well against high dimensional
    graph_data in many cases.

    Transform X into a (weighted) graph of k nearest neighbors

    The transformed graph_data is a sparse graph as returned by kneighbors_graph.

    Parameters
    ----------
    n_neighbors: int (optional, default=5)
        The number of neighbors to use in k-neighbor graph graph_data structure
        used for fast approximate nearest neighbor search. Larger values
        will result in more accurate search results at the cost of
        computation time.

    metric: string or callable (optional, default='euclidean')
        The metric to use for computing nearest neighbors. If a callable is
        used it must be a numba njit compiled function. Supported metrics
        include:

            * euclidean
            * nan_euclidean
            * manhattan
            * chebyshev
            * minkowski
            * canberra
            * braycurtis
            * mahalanobis
            * wminkowski
            * seuclidean
            * cosine
            * correlation
            * haversine
            * hamming
            * jaccard
            * dice
            * russelrao
            * kulsinski
            * rogerstanimoto
            * sokalmichener
            * sokalsneath
            * yule
            * hellinger
            * wasserstein-1d

        Pass metric arguments by name through ``metric_kwds``. For a custom
        metric with variadic arguments, pass values in positional order.

    metric_kwds: dict (optional, default {})
        Arguments to pass on to the metric, such as the ``p`` value for
        Minkowski distance.

    n_trees: int (optional, default=None)
        This implementation uses random projection forests for initialization
        of searches. This parameter controls the number of trees in that
        forest. A larger number will result in more accurate neighbor
        computation at the cost of performance. The default of None means
        a value will be chosen based on the size of the graph_data.

    leaf_size: int (optional, default=None)
        The maximum number of points in a leaf for the random projection trees.
        The default of None means a value will be chosen based on n_neighbors.

    pruning_degree_multiplier: float (optional, default=1.5)
        How aggressively to prune the graph. Since the search graph is undirected
        (and thus includes nearest neighbors and reverse nearest neighbors) vertices
        can have very high degree -- the graph will be pruned such that no
        vertex has degree greater than
        ``pruning_degree_multiplier * n_neighbors``.

    diversify_prob: float (optional, default=1.0)
        The search graph get "diversified" by removing potentially unnecessary
        edges. This controls the volume of edges removed. A value of 0.0 ensures
        that no edges get removed, and larger values result in significantly more
        aggressive edge removal. A value of 1.0 will prune all edges that it can.

    n_search_trees: int (optional, default=None)
        No longer has any effect; a single search tree is always used.

        .. deprecated:: 0.5.5
            This parameter will be removed in the next version.

    search_epsilon: float (optional, default=0.1)
        When searching for nearest neighbors of a query point this values
        controls the trade-off between accuracy and search cost. Larger values
        produce more accurate nearest neighbor results at larger computational
        cost for the search. Values should be in the range 0.0 to 0.5, but
        should probably not exceed 0.3 without good reason.

    tree_init: "auto", "leaders", True or False (optional, default="auto")
        Use overlapping leaders for dense cosine or dot data, random projection
        trees (True), or random initialization (False). "auto" chooses leaders
        for at least one million rows on those metrics with default tree
        settings. Otherwise it selects random projection trees. Leaders use
        two levels of overlapping spherical partitions, independent of the
        search tree. This can reduce build time at some cost in recall.
        Supplying an initial graph or setting n_trees=0 disables both
        partitioning methods.

    random_state: int, RandomState instance or None, optional (default: None)
        If int, random_state is the seed used by the random number generator;
        If RandomState instance, random_state is the random number generator;
        If None, the random number generator is the RandomState instance used
        by `np.random`.

    n_jobs: int or None (optional, default=None)
        The number of threads to use for index construction and preparation.
        ``None`` or ``-1`` use numba's current number of threads (all cores
        unless changed with ``numba.set_num_threads`` or the
        ``NUMBA_NUM_THREADS`` environment variable).

    low_memory: boolean (optional, default=False)
        Whether to use a lower memory, but more computationally expensive
        approach to index construction. This defaults to false as for most
        cases it speeds index construction, but if you are having issues
        with excessive memory use for your dataset consider setting this
        to True.

    propagation_width: int (optional, default=None)
        Dense construction width passed to NNDescent. The transformer
        requests n_neighbors + 1 entries internally to allow for self.

    max_candidates: int (optional, default=None)
        Limit per new and old candidate list, as in NNDescent.

    n_iters: int (optional, default=None)
        The maximum number of NN-descent iterations to perform. The
        NN-descent algorithm can abort early if limited progress is being
        made, so this only controls the worst case. Don't tweak
        this value unless you know what you're doing. The default of None means
        a value will be chosen based on the size of the graph_data.

    early_termination_value: float (optional, default=0.001)
        Controls the early abort due to limited progress. Larger values
        will result in earlier aborts, providing less accurate indexes,
        and less accurate searching. Don't tweak this value unless you know
        what you're doing.

    parallel_batch_queries: bool (optional, default=False)
        Whether to use parallelism of batched queries. This can be useful for large
        batches of queries on multicore machines, but results in performance degradation
        for single queries, so is poor for streaming use.

    verbose: bool (optional, default=False)
        Whether to print status graph_data during the computation.

    quantization: string or None (optional, default=None)
        Quantize the indexed data to speed up the searches of ``transform``
        (see :class:`NNDescent` for the options and the metrics each supports).
        The k-neighbor graph of the training data returned by
        ``fit_transform`` is not affected.

    rerank_precision: string (optional, default="float32")
        With SQ8, SQ4 or rotated SQ4, the precision of the data the
        best candidates are reranked with (see :class:`NNDescent`).

    quantization_dims: int, float or None (optional, default=None)
        With ``"sq8"`` or ``"sq4"`` quantization, search over codes of the
        data's top principal components (see :class:`NNDescent`).

    progressive_build: "auto", True, "sq8" or False (optional, default="auto")
        Whether to run the early phases of index construction on 8-bit codes
        (see :class:`NNDescent`).

    Examples
    --------
    >>> from sklearn.manifold import Isomap
    >>> from pynndescent import PyNNDescentTransformer
    >>> from sklearn.pipeline import make_pipeline
    >>> estimator = make_pipeline(
    ...     PyNNDescentTransformer(n_neighbors=5),
    ...     Isomap(neighbors_algorithm='precomputed'))
    """

    def __init__(
        self,
        n_neighbors=30,
        metric="euclidean",
        metric_kwds=None,
        n_trees=None,
        leaf_size=None,
        search_epsilon=0.1,
        pruning_degree_multiplier=1.5,
        diversify_prob=1.0,
        n_search_trees=None,
        tree_init="auto",
        random_state=None,
        n_jobs=None,
        low_memory=True,
        max_candidates=None,
        n_iters=None,
        early_termination_value=0.001,
        parallel_batch_queries=False,
        verbose=False,
        quantization=None,
        rerank_precision="float32",
        quantization_dims=None,
        progressive_build="auto",
        propagation_width=None,
    ):

        self.n_neighbors = n_neighbors
        self.metric = metric
        self.metric_kwds = metric_kwds
        self.n_trees = n_trees
        self.leaf_size = leaf_size
        self.search_epsilon = search_epsilon
        self.pruning_degree_multiplier = pruning_degree_multiplier
        self.diversify_prob = diversify_prob
        self.n_search_trees = n_search_trees
        self.tree_init = tree_init
        self.random_state = random_state
        self.low_memory = low_memory
        self.max_candidates = max_candidates
        self.n_iters = n_iters
        self.early_termination_value = early_termination_value
        self.n_jobs = n_jobs
        self.parallel_batch_queries = parallel_batch_queries
        self.verbose = verbose
        self.quantization = quantization
        self.rerank_precision = rerank_precision
        self.quantization_dims = quantization_dims
        self.progressive_build = progressive_build
        self.propagation_width = propagation_width

    def fit(self, X, y=None, *, compress_index=True):
        """Fit the PyNNDescent transformer to build KNN graphs with
        neighbors given by the dataset X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Sample graph_data

        y : ignored

        compress_index : bool (optional, default=True)
            Whether to compress the fitted index (see
            ``NNDescent.compress_index``), discarding data needed only for
            construction. This makes the transformer smaller to store.

        Returns
        -------
        transformer : PyNNDescentTransformer
            The trained transformer
        """
        self.n_samples_fit = X.shape[0]

        if self.metric_kwds is None:
            metric_kwds = {}
        else:
            metric_kwds = self.metric_kwds

        if self.verbose:
            print(ts(), "Creating index")

        # Compatibility with sklearn, which doesn't consider
        # a point its own neighbor for these purposes.
        effective_n_neighbors = self.n_neighbors + 1

        self.index_ = NNDescent(
            X,
            metric=self.metric,
            metric_kwds=metric_kwds,
            n_neighbors=effective_n_neighbors,
            n_trees=self.n_trees,
            leaf_size=self.leaf_size,
            pruning_degree_multiplier=self.pruning_degree_multiplier,
            diversify_prob=self.diversify_prob,
            n_search_trees=self.n_search_trees,
            tree_init=self.tree_init,
            random_state=self.random_state,
            low_memory=self.low_memory,
            max_candidates=self.max_candidates,
            n_iters=self.n_iters,
            delta=self.early_termination_value,
            n_jobs=self.n_jobs,
            compressed=compress_index,
            parallel_batch_queries=self.parallel_batch_queries,
            verbose=self.verbose,
            quantization=self.quantization,
            rerank_precision=self.rerank_precision,
            quantization_dims=self.quantization_dims,
            progressive_build=self.progressive_build,
            propagation_width=self.propagation_width,
        )

        return self

    def transform(self, X, y=None):
        """Computes the (weighted) graph of Neighbors for points in X

        Parameters
        ----------
        X : array-like, shape (n_samples_transform, n_features)
            Sample graph_data

        Returns
        -------
        Xt : CSR sparse matrix, shape (n_samples_transform, n_samples_fit)
            Xt[i, j] is assigned the weight of edge that connects i to j.
            Only the neighbors have an explicit value.
        """

        if X is None:
            n_samples_transform = self.n_samples_fit
        else:
            n_samples_transform = X.shape[0]

        if X is None:
            neighbor_graph = self.index_.neighbor_graph
            if neighbor_graph is None:
                raise ValueError(
                    "transform(None) needs the neighbor graph of the training data, "
                    "which a compressed index discards once it is queried. Call "
                    "fit(X, compress_index=False) to keep it, or use fit_transform."
                )
            indices, distances = neighbor_graph
        else:
            indices, distances = self.index_.query(
                X, k=self.n_neighbors, epsilon=self.search_epsilon
            )

        if self.verbose:
            print(ts(), "Constructing neighbor matrix")
        # Build CSR directly so rows stay in distance order. Converting from
        # COO sorts by column (vertex ID) and allocates a row ID per edge.
        ptr_dtype = np.int64 if indices.size > np.iinfo(np.int32).max else np.int32
        cols = indices.ravel()
        values = distances.ravel()
        if cols.size and cols.min() < 0:
            # Some rows lack comparable neighbors and have -1 padding.
            keep = indices >= 0
            indptr = np.empty(n_samples_transform + 1, dtype=ptr_dtype)
            indptr[0] = 0
            np.cumsum(keep.sum(axis=1), out=indptr[1:])
            cols, values = indices[keep], distances[keep]
        else:
            indptr = np.arange(n_samples_transform + 1, dtype=ptr_dtype)
            indptr *= indices.shape[1]
        return csr_array(
            (values, cols, indptr),
            shape=(n_samples_transform, self.n_samples_fit),
            dtype=np.float32,
        )

    def fit_transform(self, X, y=None, **fit_params):
        """Fit to graph_data, then transform it.

        Fits transformer to X and y with optional parameters fit_params
        and returns a transformed version of X.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            Training set.

        y : ignored

        Returns
        -------
        Xt : CSR sparse matrix, shape (n_samples, n_samples)
            Xt[i, j] is assigned the weight of edge that connects i to j.
            Only the neighbors have an explicit value.
            The diagonal is always explicit.
        """
        self.fit(X, compress_index=False)
        result = self.transform(X=None)

        if self.verbose:
            print(ts(), "Compressing index")
        self.index_.compress_index()

        return result

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # The transform output is float32 for float32 and float64 input.
        tags.transformer_tags.preserves_dtype = ["float32"]
        return tags
