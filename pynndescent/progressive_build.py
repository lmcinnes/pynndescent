"""Progressive-precision NN-descent for high-dimensional dense data.

For dense float32 data with many features, most of the cost of building the
kNN graph is distance evaluations in the RP-tree leaf join and the first
NN-descent iterations. Those phases only need to find roughly the right
neighbours, so they run on 8-bit scalar-quantized codes, scored with the
integer dot product kernels of ``pynndescent.integer_dot`` (4-6x faster than
float32 at 784-4096 features). The approximate phase keeps a wider heap
(``APPROX_WIDTH * n_neighbors``); at the switch every heap entry is re-scored
exactly and the heaps are truncated to ``n_neighbors``, and float32
NN-descent runs to convergence from there. The wider heap is what keeps the
quality: pairs compared under the codes are not compared again, so the true
neighbours have to survive the approximate phase somewhere in the heap.

Where neighbours are closer together than the codes can resolve, they do not
survive: the codes order such points at random. Rows whose exact order disagrees
with their approximate order (``MAX_DISORDER``) therefore have all their edges
marked new at the switch, so that float32 NN-descent joins them again, and
identical rows are linked to each other directly. When most of the data is
like that the approximate phase is no use, so ``usable_build_codes`` checks a
sample of the leaves first, and the build runs on float32 throughout.

The codes and distances are those of the quantized search
(``quantized_search``): each point ``p`` acts as a query, with int8 weights
``w_p`` (from ``_integer_query``), and its distance to ``q`` is
``offset_p + scale_p * <w_p, c_q> (+ |c_q|^2_s)``, expressed in the exact
metric's units (squared euclidean, or alternative dot), so approximate and
exact distances can share a heap. Code and weight rows are zero-padded to
whole 64-byte cache lines and start on one; each row's scalars (code norm,
weight offset and scale) are packed into one aligned 16-byte record.

The returned graph has exact distances.
"""
import numba
import numpy as np

from pynndescent import leader_join
from pynndescent.leader_join import _prefetch_point
from pynndescent.distances import alternative_dot, squared_euclidean
from pynndescent.duplicates import duplicate_groups
from pynndescent.integer_dot import MAX_CODE_BYTES, dot4_u8, dot_u8
from pynndescent.kernels import (
    KERNEL_ALT_DOT,
    KERNEL_SQEUCLIDEAN,
    _emit,
    _emit_to,
    _sq8_alt_dot,
    _sq8_sqeuclidean,
    four_distances_at,
    sq8_strip_sums,
    generate_graph_update_array_batched,
    pack_candidates,
)
from pynndescent.quantized_search import (
    _code_statistics,
    _encode_sq8,
    _integer_query,
    code_layout_scales,
)
from pynndescent.search import default_prefetch_lines
from pynndescent.utils import (
    apply_graph_update_array,
    apply_sorted_graph_update_array,
    build_candidates_owner,
    candidate_order,
    deheap_sort,
    leaf_tree_ranges,
    make_heap,
    prefetch_row,
    sort_updates_by_block,
    tau_rand_int,
    checked_flagged_heap_push,
    CANDIDATE_CAP_MULTIPLIER,
)

# Automatic selection stays conservative. Shorter vectors can opt in
# with progressive_build=True or "sq8".
MIN_DIMENSION = 512
APPROX_WIDTH = 1.25
# SQ8 iterations before switching to float32; None runs them until the update
# count converges on the codes (bounded by n_iters).
APPROX_ITERS = None
# Share of a row's neighbour pairs that the codes may order wrongly before the
# row is joined again on exact distances. The 99th percentile over rows is about
# 0.05 on embeddings (agnews, landmark), and random order gives 0.5.
MAX_DISORDER = 0.1
CACHE_LINE = 64
# The initialisation forest of wide data is built on a Gaussian random
# projection to TREE_DIMENSION features, with TREE_MULTIPLIER times the trees.
TREE_PROJECTION_MIN_DIMENSION = 1024
TREE_DIMENSION = 128
TREE_MULTIPLIER = 1.5


def project_for_trees(data, seed, n_threads, dims=TREE_DIMENSION):
    """``data`` times a Gaussian (n_features, dims) matrix, to build the
    initialisation forest on.

    The leaf join only needs leaves of roughly nearby points, and splits of a
    random low-dimensional projection give those about as well as splits of
    the data itself (Johnson-Lindenstrauss), at a fraction of the memory
    traffic: building a forest is memory bound on wide data, since every level
    reads every row and its node's hyperplane.
    """
    from threadpoolctl import threadpool_limits

    basis = np.random.default_rng(seed).standard_normal(
        (data.shape[1], dims), dtype=np.float32
    )
    out = np.empty((data.shape[0], dims), dtype=np.float32)
    with threadpool_limits(limits=n_threads, user_api="blas"):
        for start in range(0, data.shape[0], 65536):
            np.matmul(data[start : start + 65536], basis, out=out[start : start + 65536])
    return out


def progressive_build_applies(kernel, data):
    """Whether ``progressive_nn_descent`` supports (and helps) this build."""
    return (
        kernel in (KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT)
        and data.ndim == 2
        and MIN_DIMENSION <= data.shape[1] <= MAX_CODE_BYTES
        and data.shape[0] > 1
    )


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------


def _aligned_empty(shape, dtype):
    n_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    alignment = 2 * CACHE_LINE
    buffer = np.empty(n_bytes + alignment, dtype=np.uint8)
    offset = -buffer.ctypes.data % alignment
    return buffer[offset : offset + n_bytes].view(dtype).reshape(shape)


@numba.njit(parallel=True, cache=True)
def _column_ranges(data):
    n, dim = data.shape
    n_chunks = min(n, 256)
    chunk = (n + n_chunks - 1) // n_chunks
    mins = np.empty((n_chunks, dim), dtype=np.float32)
    maxs = np.empty((n_chunks, dim), dtype=np.float32)
    for c in numba.prange(n_chunks):
        lo = mins[c]
        hi = maxs[c]
        lo[:] = np.inf
        hi[:] = -np.inf
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            row = data[i]
            for j in range(dim):
                lo[j] = min(lo[j], row[j])
                hi[j] = max(hi[j], row[j])
    lo = mins[0].copy()
    hi = maxs[0].copy()
    for c in range(1, n_chunks):
        for j in range(dim):
            lo[j] = min(lo[j], mins[c, j])
            hi[j] = max(hi[j], maxs[c, j])
    return lo, hi


@numba.njit(parallel=True, fastmath=True, cache=True)
def _row_weights(data, kernel, offsets, scales, lo, hi, code_means, code_norms, weights,
                 meta, n_chunks):
    """Each row as int8 query weights. The row is clamped to the code range
    first, as its codes are: an out-of-range value would otherwise set the int8
    step and round the weights of every other feature of the row to zero."""
    n, dim = data.shape
    with_norms = code_norms.shape[0] == n
    chunk = (n + n_chunks - 1) // n_chunks
    for c in numba.prange(n_chunks):
        row = np.empty(dim, dtype=np.float32)
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            for j in range(dim):
                row[j] = min(max(data[i, j], lo[j]), hi[j])
            # shift and mips_const are 0: the build only uses the squared
            # euclidean and alternative dot kernels (mips builds as euclidean).
            w, off, sc, _ = _integer_query(
                kernel, 8, row, np.float32(0.0), np.float32(0.0), offsets, scales, code_means,
                code_norms,
            )
            weights[i] = w
            meta[i, 0] = code_norms[i, 0] if with_norms else np.float32(0.0)
            meta[i, 1] = off
            meta[i, 2] = sc
            meta[i, 3] = np.float32(0.0)


def sq8_build_codes(data):
    """(codes, lo, scales, hi): SQ8 codes of ``data`` for the build phase.

    Each feature's code range spans its full range, or its ``CLIP_QUANTILE``..
    ``1 - CLIP_QUANTILE`` sample quantiles when it has outliers (see
    :func:`_clipped_column_ranges`). Rows are zero-padded to cache lines.
    """
    n, dim = data.shape
    lo, hi = _clipped_column_ranges(data)
    scales = (hi - lo) / np.float32(255.0)
    # Features with a (near) constant value would get denormal scales whose
    # inverse overflows; they carry no distance information, so any scale does.
    scales = np.where(
        scales > np.finfo(np.float32).tiny * 255.0, scales, np.float32(1.0)
    ).astype(np.float32)
    lo = lo.astype(np.float32)
    width = -(-dim // CACHE_LINE) * CACHE_LINE
    codes = _aligned_empty((n, width), np.uint8)
    codes[:, dim:] = 0
    _encode_sq8(data, lo, (np.float32(1.0) / scales).astype(np.float32), codes[:, :dim])
    return codes, lo, scales, hi


def encode_sq8_build(data, kernel, codes=None):
    """(codes, weights, meta) for the approximate build phase of ``data``.

    Each feature's code range spans its ``CLIP_QUANTILE``..``1 - CLIP_QUANTILE``
    quantiles (estimated on a row sample) rather than its full min/max: a few
    extreme values would otherwise stretch the range until nearly every row
    falls into a handful of codes (one value 1000 std out squeezes 98% of a
    feature into ~1 code, and the approximate phase goes blind). Values outside
    the range are clamped to the end codes; the exact re-score repairs the few
    rows this distorts.

    ``codes`` may be a :func:`sq8_build_codes` result for ``data`` (e.g. the
    codes the initialisation forest was built on), which is then reused.
    """
    n, dim = data.shape
    if codes is None:
        codes = sq8_build_codes(data)
    codes, offsets, scales, hi = codes
    lo = offsets
    width = codes.shape[1]
    layout = code_layout_scales(scales, 8, width)
    means, norms = _code_statistics(codes, layout, kernel == KERNEL_SQEUCLIDEAN)
    weights = _aligned_empty((n, 1, width), np.int8)
    meta = _aligned_empty((n, 4), np.float32)
    _row_weights(data, kernel, offsets, scales, lo, hi, means, norms, weights, meta,
                 4 * numba.get_num_threads())
    return codes, weights, meta


CLIP_QUANTILE = 1e-3
CLIP_SAMPLE = 50_000
# A feature is clipped only when its full range is this many times its
# quantile range: an outlier, not a tail. A Gaussian feature's full range is
# about 1.5x its 0.1%..99.9% range; clamping genuine tails costs recall.
CLIP_RATIO = 4.0


@numba.njit(parallel=True, cache=True)
def _column_quantiles(sample, q):
    m, dim = sample.shape
    lo = np.empty(dim, dtype=np.float32)
    hi = np.empty(dim, dtype=np.float32)
    k_lo = int(q * (m - 1))
    k_hi = (m - 1) - k_lo
    for j in numba.prange(dim):
        column = np.sort(sample[:, j].copy())
        lo[j] = column[k_lo]
        hi[j] = column[k_hi]
    return lo, hi


def _clipped_column_ranges(data):
    """Per-feature (lo, hi): sample quantiles for features with outliers (full
    range over ``CLIP_RATIO`` times the quantile range), the full range for the
    rest, and for features whose quantile range is degenerate (e.g. a gene
    expressed in < 0.1% of cells)."""
    n = data.shape[0]
    full_lo, full_hi = _column_ranges(data)
    if n <= 1000:
        return full_lo, full_hi
    rows = np.sort(np.random.default_rng(0).choice(n, min(n, CLIP_SAMPLE), replace=False))
    lo, hi = _column_quantiles(np.ascontiguousarray(data[rows]), CLIP_QUANTILE)
    clip = (hi > lo) & ((full_hi - full_lo) > CLIP_RATIO * (hi - lo))
    lo = np.where(clip, lo, full_lo).astype(np.float32)
    hi = np.where(clip, hi, full_hi).astype(np.float32)
    return lo, hi


# --------------------------------------------------------------------------
# Approximate local joins
# --------------------------------------------------------------------------


@numba.njit(inline="always")
def _to_distance(kernel, off, sc, s, meta, q):
    if kernel == KERNEL_SQEUCLIDEAN:
        return _sq8_sqeuclidean(off, sc, s, meta[q, 0])
    return _sq8_alt_dot(off, sc, s)


@numba.njit(inline="always", fastmath=True, boundscheck=False)
def _join_row(update_array, t, idx, max_updates, p, thresh_p, cands, start, heap_d, codes,
              weights, meta, kernel):
    """Score p against cands[start:] (four at a time) and emit improving pairs."""
    w = weights[p]
    off = meta[p, 1]
    sc = meta[p, 2]
    end = cands.shape[0]
    k = start
    while k < end:
        if idx >= max_updates:
            break
        if (
            k + 4 <= end
            and idx + 4 <= max_updates
            and cands[k] >= 0
            and cands[k + 1] >= 0
            and cands[k + 2] >= 0
            and cands[k + 3] >= 0
            and cands[k] != p
            and cands[k + 1] != p
            and cands[k + 2] != p
            and cands[k + 3] != p
        ):
            q0 = cands[k]
            q1 = cands[k + 1]
            q2 = cands[k + 2]
            q3 = cands[k + 3]
            s0, s1, s2, s3 = dot4_u8(codes, q0, q1, q2, q3, w)
            d0 = _to_distance(kernel, off, sc, s0, meta, q0)
            d1 = _to_distance(kernel, off, sc, s1, meta, q1)
            d2 = _to_distance(kernel, off, sc, s2, meta, q2)
            d3 = _to_distance(kernel, off, sc, s3, meta, q3)
            idx = _emit(update_array, t, idx, p, q0, d0, thresh_p, heap_d)
            idx = _emit(update_array, t, idx, p, q1, d1, thresh_p, heap_d)
            idx = _emit(update_array, t, idx, p, q2, d2, thresh_p, heap_d)
            idx = _emit(update_array, t, idx, p, q3, d3, thresh_p, heap_d)
            k += 4
        else:
            q = cands[k]
            if q >= 0 and q != p:
                s = dot_u8(codes, q, w)
                d = _to_distance(kernel, off, sc, s, meta, q)
                idx = _emit(update_array, t, idx, p, q, d, thresh_p, heap_d)
            k += 1
    return idx


@numba.njit(inline="always", fastmath=True, boundscheck=False)
def _emit_sums(update_array, t, idx, max_updates, p, thresh_p, cands, sums, start, end,
               thresholds, norms, meta, kernel):
    """Emit p's pairs with cands[start:end] from their integer sums, exactly as
    :func:`_join_row` would (skipping p itself, stopping when full).
    ``thresholds`` and ``norms`` are the gathered heap thresholds and (for
    squared euclidean) code norms of ``cands``."""
    off = meta[p, 1]
    sc = meta[p, 2]
    for c in range(start, end):
        if idx >= max_updates:
            break
        q = cands[c]
        if q != p:
            if kernel == KERNEL_SQEUCLIDEAN:
                d = _sq8_sqeuclidean(off, sc, sums[c], norms[c])
            else:
                d = _sq8_alt_dot(off, sc, sums[c])
            idx = _emit_to(update_array, t, idx, p, q, d, thresh_p, thresholds[c])
    return idx


@numba.njit(inline="always")
def _gather(cands, n, heap_d, meta, thresholds, norms, kernel):
    """Heap thresholds (and squared euclidean code norms) of cands[:n]; neither
    changes while updates are generated."""
    for c in range(n):
        q = cands[c]
        thresholds[c] = heap_d[q, 0]
        if kernel == KERNEL_SQEUCLIDEAN:
            norms[c] = meta[q, 0]


@numba.njit(inline="always", fastmath=True,
            locals={"p": numba.int32, "thresh_p": numba.float32})
def _join_candidates_thread(t, update_array, new_block, old_block, heap_d, codes, weights,
                            meta, lines, rows_per_thread, kernel, order):
    width = new_block.shape[1] + old_block.shape[1]
    row = np.empty(width, dtype=np.int32)
    sums = np.empty((4, width), dtype=np.int32)
    thresholds = np.empty(width, dtype=np.float32)
    norms = np.empty(width, dtype=np.float32)
    max_updates = update_array.shape[1]
    idx = 0
    for r in range(t * rows_per_thread, min((t + 1) * rows_per_thread, len(order))):
        if idx >= max_updates:
            break
        i = order[r]
        n_new, end = pack_candidates(new_block[i], old_block[i], row)
        for j in range(end):
            _prefetch_point(codes, weights, meta, row[j], lines, j < n_new)
        # A strip scores the suffix in one pass, even across the new/old
        # boundary. Only new candidates can be the left side of a pair.
        if n_new >= 4:
            _gather(row, end, heap_d, meta, thresholds, norms, kernel)
        s = 0
        while s + 4 <= n_new and idx < max_updates:
            sq8_strip_sums(codes, weights, row, s, end, sums)
            for u in range(4):
                j = s + u
                idx = _emit_sums(update_array, t, idx, max_updates, row[j], thresholds[j],
                                 row, sums[u], j + 1, end, thresholds, norms, meta, kernel)
            s += 4
        for j in range(s, n_new):
            if idx >= max_updates:
                break
            p = row[j]
            idx = _join_row(update_array, t, idx, max_updates, p, heap_d[p, 0], row[:end],
                            j + 1, heap_d, codes, weights, meta, kernel)
    return idx


@numba.njit(inline="always", fastmath=True,
            locals={"p": numba.int32, "thresh_p": numba.float32})
def _join_leaves_thread(t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
                        leaves_per_thread, kernel):
    n_leaves = leaf_block.shape[0]
    max_updates = update_array.shape[1]
    idx = 0
    for leaf in range(t * leaves_per_thread, min(n_leaves, (t + 1) * leaves_per_thread)):
        row = leaf_block[leaf]
        length = _leaf_length(row)
        row = row[:length]
        for i in range(length):
            _prefetch_point(codes, weights, meta, row[i], lines, True)
        for i in range(length - 1):
            p = row[i]
            idx = _join_row(update_array, t, idx, max_updates, p, heap_d[p, 0], row, i + 1,
                            heap_d, codes, weights, meta, kernel)
    return idx


# The metric is a literal in each entry point (not an argument), so the
# per-distance branches on it fold away; dispatching on it at run time costs
# the integer kernels ~20ns per distance.


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_candidates_sqeuclidean(update_array, n_updates_per_thread, new_block, old_block,
                                 heap_d, codes, weights, meta, lines, n_threads, order):
    rows_per_thread = len(order) // n_threads + 1
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_candidates_thread(
            t, update_array, new_block, old_block, heap_d, codes, weights, meta, lines,
            rows_per_thread, 1, order,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_candidates_alternative_dot(update_array, n_updates_per_thread, new_block,
                                     old_block, heap_d, codes, weights, meta, lines,
                                     n_threads, order):
    rows_per_thread = len(order) // n_threads + 1
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_candidates_thread(
            t, update_array, new_block, old_block, heap_d, codes, weights, meta, lines,
            rows_per_thread, 2, order,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_sqeuclidean(update_array, n_updates_per_thread, leaf_block, heap_d, codes,
                             weights, meta, lines, n_threads):
    leaves_per_thread = (leaf_block.shape[0] + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_leaves_thread(
            t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
            leaves_per_thread, 1,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_alternative_dot(update_array, n_updates_per_thread, leaf_block, heap_d,
                                 codes, weights, meta, lines, n_threads):
    leaves_per_thread = (leaf_block.shape[0] + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_leaves_thread(
            t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
            leaves_per_thread, 2,
        )


@numba.njit(inline="always", fastmath=True)
def _push_both(indices, distances, flags, p, q, d):
    # The same checks as _emit: a side is pushed only if d is below its root.
    if d < distances[p, 0]:
        checked_flagged_heap_push(distances[p], indices[p], flags[p], d, q, np.uint8(1))
    if d < distances[q, 0]:
        checked_flagged_heap_push(distances[q], indices[q], flags[q], d, p, np.uint8(1))


@numba.njit(inline="always", fastmath=True, boundscheck=False,
            locals={"p": numba.int32, "q": numba.int32})
def _join_leaf_direct(row, indices, distances, flags, codes, weights, meta, lines, kernel):
    """All pairs of one leaf (``row`` truncated at its first -1), pushed
    straight into both heaps in the order :func:`_join_leaves_thread` emits them."""
    length = row.shape[0]
    for i in range(length):
        _prefetch_point(codes, weights, meta, row[i], lines, True)
    sums = np.empty((4, length), dtype=np.int32)
    for start in range(0, length, 4):
        sq8_strip_sums(codes, weights, row, start, length, sums)
        for j in range(start, min(start + 4, length)):
            p = row[j]
            off = meta[p, 1]
            sc = meta[p, 2]
            for c in range(j + 1, length):
                q = row[c]
                d = _to_distance(kernel, off, sc, sums[j - start, c], meta, q)
                _push_both(indices, distances, flags, p, q, d)


@numba.njit(inline="always")
def _leaf_length(row):
    for i in range(row.shape[0]):
        if row[i] < 0:
            return i
    return row.shape[0]


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_direct_sqeuclidean(tree_ranges, leaf_array, indices, distances, flags,
                                    codes, weights, meta, lines):
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            row = leaf_array[leaf]
            _join_leaf_direct(row[: _leaf_length(row)], indices, distances, flags, codes,
                              weights, meta, lines, 1)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_direct_alternative_dot(tree_ranges, leaf_array, indices, distances, flags,
                                        codes, weights, meta, lines):
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            row = leaf_array[leaf]
            _join_leaf_direct(row[: _leaf_length(row)], indices, distances, flags, codes,
                              weights, meta, lines, 2)


# --------------------------------------------------------------------------
# Switch to exact distances
# --------------------------------------------------------------------------


@numba.njit(inline="always", fastmath=True, boundscheck=False)
def _rescore_rows(t, rows_per_thread, order, indices, flags, data, k_out, out_i, out_d,
                  out_f, kernel, lines):
    """Exact distances to each heap entry, four at a time, keeping the k_out
    nearest. Rescoring is bound by gathering the rows of the entries, so the
    next point's rows are prefetched while the current one is scored."""
    n, k_in = indices.shape
    d = np.empty(k_in, dtype=np.float32)
    lo = t * rows_per_thread
    hi = min(n, (t + 1) * rows_per_thread)
    if lo < hi:
        for j in range(k_in):
            if indices[order[lo], j] >= 0:
                prefetch_row(data, indices[order[lo], j], lines)
    for r in range(lo, hi):
        i = order[r]
        if r + 1 < hi:
            following = order[r + 1]
            prefetch_row(data, following, lines)
            for j in range(k_in):
                q = indices[following, j]
                if q >= 0:
                    prefetch_row(data, q, lines)
        x = data[i]
        row = indices[i]
        j = 0
        while j < k_in:
            if (
                j + 4 <= k_in
                and row[j] >= 0
                and row[j + 1] >= 0
                and row[j + 2] >= 0
                and row[j + 3] >= 0
            ):
                four_distances_at(x, data, row, j, d[j:], kernel)
                j += 4
            else:
                q = row[j]
                if q < 0:
                    d[j] = np.inf
                elif kernel == KERNEL_SQEUCLIDEAN:
                    d[j] = squared_euclidean(x, data[q])
                else:
                    d[j] = alternative_dot(x, data[q])
                j += 1
        ranked = np.argsort(d)
        # Lay out as a valid max-heap: descending order.
        for s in range(k_out):
            src = ranked[k_out - 1 - s]
            out_i[i, s] = indices[i, src]
            out_d[i, s] = d[src]
            out_f[i, s] = flags[i, src]


@numba.njit(parallel=True, fastmath=True, cache=True)
def _rescore_sqeuclidean(indices, flags, data, k_out, order, out_i, out_d, out_f, n_threads,
                         lines):
    rows_per_thread = indices.shape[0] // n_threads + 1
    for t in numba.prange(n_threads):
        _rescore_rows(t, rows_per_thread, order, indices, flags, data, k_out, out_i, out_d,
                      out_f, 1, lines)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _rescore_alternative_dot(indices, flags, data, k_out, order, out_i, out_d, out_f,
                             n_threads, lines):
    rows_per_thread = indices.shape[0] // n_threads + 1
    for t in numba.prange(n_threads):
        _rescore_rows(t, rows_per_thread, order, indices, flags, data, k_out, out_i, out_d,
                      out_f, 2, lines)


@numba.njit(parallel=True, cache=True)
def _renew_disordered_rows(indices, approx, out_i, out_d, out_f, limit):
    """Mark all edges of a rescored row new if the codes could not order them.

    ``indices`` and ``approx`` are the approximate heaps, and ``out_*`` the
    rescored ones. A row's disorder is the share of its kept pairs, other than
    those at equal exact distances, that the approximate distances order the
    other way (or, counting half, not at all).
    """
    k = out_i.shape[1]
    for i in numba.prange(out_i.shape[0]):
        before = np.empty(k, dtype=np.float32)
        for a in range(k):
            before[a] = np.inf
            for j in range(indices.shape[1]):
                if indices[i, j] == out_i[i, a]:
                    before[a] = approx[i, j]
                    break
        pairs = 0
        disorder = 0.0
        for a in range(k):
            if out_i[i, a] < 0:
                continue
            for b in range(a):
                if out_i[i, b] < 0 or out_d[i, a] == out_d[i, b]:
                    continue
                pairs += 1
                if before[a] == before[b]:
                    disorder += 0.5
                elif (before[a] < before[b]) != (out_d[i, a] < out_d[i, b]):
                    disorder += 1.0
        if disorder > limit * pairs:
            for a in range(k):
                if out_i[i, a] >= 0:
                    out_f[i, a] = 1


@numba.njit(parallel=True, cache=True)
def _link_duplicates(indices, distances, flags, data, members, starts, kernel):
    """Push each row's identical rows (up to a heap of them) into its heap, at
    their exact distances. Each row is in one group, so has one writer."""
    k = indices.shape[1]
    for g in numba.prange(starts.shape[0] - 1):
        size = starts[g + 1] - starts[g]
        for a in range(size):
            p = members[starts[g] + a]
            for step in range(1, min(size, k + 1)):
                q = members[starts[g] + (a + step) % size]
                if kernel == KERNEL_SQEUCLIDEAN:
                    d = np.float32(squared_euclidean(data[p], data[q]))
                else:
                    d = np.float32(alternative_dot(data[p], data[q]))
                checked_flagged_heap_push(distances[p], indices[p], flags[p], d, q,
                                          np.uint8(1))


@numba.njit(cache=True)
def leaf_order(leaf_array, n):
    """Points in order of first appearance in the leaves (a permutation of range(n)).

    Re-scoring is memory bound; visiting points in leaf order keeps the rows of
    their neighbours, mostly in the same leaves, in cache."""
    seen = np.zeros(n, dtype=np.uint8)
    order = np.empty(n, dtype=np.int64)
    m = 0
    for i in range(leaf_array.shape[0]):
        for j in range(leaf_array.shape[1]):
            q = leaf_array[i, j]
            if q < 0:
                break
            if not seen[q]:
                seen[q] = 1
                order[m] = q
                m += 1
                if m == n:
                    return order
    for q in range(n):
        if not seen[q]:
            order[m] = q
            m += 1
    return order


@numba.njit(fastmath=True, cache=True, locals={"d": numba.float32, "idx": numba.int32})
def _init_random_exact(n_neighbors, data, heap, rng_state, kernel):
    """``init_random`` for the approximate phase (exact distances are fine there)."""
    for i in range(data.shape[0]):
        if heap[0][i, 0] < 0.0:
            for j in range(n_neighbors - np.sum(heap[0][i] >= 0.0)):
                idx = np.abs(tau_rand_int(rng_state)) % data.shape[0]
                while data.shape[0] > 1 and idx == i:
                    idx = np.abs(tau_rand_int(rng_state)) % data.shape[0]
                if kernel == KERNEL_SQEUCLIDEAN:
                    d = squared_euclidean(data[idx], data[i])
                else:
                    d = alternative_dot(data[idx], data[i])
                checked_flagged_heap_push(heap[1][i], heap[0][i], heap[2][i], d, idx,
                                          np.uint8(1))


# --------------------------------------------------------------------------
# Are the codes fine enough?
# --------------------------------------------------------------------------


@numba.njit(parallel=True, cache=True)
def _leaf_disorder(leaves, n_rows, k, data, codes, weights, meta, kernel):
    """For ``n_rows`` rows of each leaf, the share of pairs of their ``k``
    nearest leaf members that the codes order wrongly (as in
    :func:`_renew_disordered_rows`)."""
    n_leaves, width = leaves.shape
    out = np.zeros((n_leaves, n_rows), dtype=np.float32)
    for r in numba.prange(n_leaves * n_rows):
        leaf = leaves[r // n_rows]
        size = _leaf_length(leaf)
        a = (r % n_rows) * size // n_rows
        p = leaf[a]
        exact = np.full(size, np.inf, dtype=np.float32)
        for j in range(size):
            if j != a:
                if kernel == KERNEL_SQEUCLIDEAN:
                    exact[j] = squared_euclidean(data[p], data[leaf[j]])
                else:
                    exact[j] = alternative_dot(data[p], data[leaf[j]])
        near = np.argsort(exact)[: min(k, size - 1)]
        approx = np.empty(near.shape[0], dtype=np.float32)
        for j in range(near.shape[0]):
            q = leaf[near[j]]
            total = dot_u8(codes, q, weights[p])
            approx[j] = _to_distance(kernel, meta[p, 1], meta[p, 2], total, meta, q)
        pairs = 0
        wrong = 0.0
        for j in range(near.shape[0]):
            for i in range(j):  # i is at least as near as j
                if exact[near[i]] < exact[near[j]]:
                    pairs += 1
                    if approx[i] == approx[j]:
                        wrong += 0.5
                    elif approx[i] > approx[j]:
                        wrong += 1.0
        if pairs:
            out[r // n_rows, r % n_rows] = wrong / pairs
    return out


COARSE_SAMPLE_LEAVES = 64
COARSE_SAMPLE_ROWS = 16
# Mean sampled disorder from which a build stays on float32. Embeddings (agnews,
# landmark, yahoo, inaturalist, glove) measure 0.004-0.022. On synthetic clusters
# of shrinking width, quantized builds start losing recall at about 0.06.
COARSE_DISORDER = 0.05


def sample_disorder(data, leaf_array, k, kernel, codes):
    """:func:`_leaf_disorder` of a sample of rows. ``codes`` is a
    :func:`sq8_build_codes` result for ``data``."""
    usable = np.flatnonzero(np.count_nonzero(leaf_array[:, :3] >= 0, axis=1) == 3)
    if usable.shape[0] == 0:
        return np.zeros((0, COARSE_SAMPLE_ROWS), dtype=np.float32)
    if usable.shape[0] > COARSE_SAMPLE_LEAVES:
        usable = np.sort(
            np.random.default_rng(0).choice(usable, COARSE_SAMPLE_LEAVES, replace=False)
        )
    leaves = leaf_array[usable]
    # Encode just the sampled rows. Their code means differ from those of all
    # the data, but only add a constant to each row's distances.
    rows, local = np.unique(leaves[leaves >= 0], return_inverse=True)
    sampled = np.full(leaves.shape, -1, dtype=np.int32)
    sampled[leaves >= 0] = local
    values = np.ascontiguousarray(data[rows])
    row_codes = _aligned_empty((rows.shape[0], codes[0].shape[1]), np.uint8)
    row_codes[:] = codes[0][rows]
    row_codes, weights, meta = encode_sq8_build(values, kernel, (row_codes, *codes[1:]))
    return _leaf_disorder(
        sampled, COARSE_SAMPLE_ROWS, k, values, row_codes, weights, meta, kernel
    )


def usable_build_codes(data, leaf_array, k, kernel, codes=None):
    """:func:`sq8_build_codes` of ``data`` (``codes`` if given), or None if they
    are too coarse to order close neighbours in much of the data."""
    if codes is None:
        codes = sq8_build_codes(data)
    disorder = sample_disorder(data, leaf_array, k, kernel, codes)
    if disorder.size > 0 and float(disorder.mean()) > COARSE_DISORDER:
        return None
    return codes


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _apply(heap, updates, n_updates, sorted_updates, offsets, n, n_threads):
    if n_threads > 1:
        sort_updates_by_block(updates, n_updates, sorted_updates, offsets, n, n_threads)
        return apply_sorted_graph_update_array(heap, sorted_updates, offsets, n_threads)
    return apply_graph_update_array(heap, updates, n_updates, n_threads)


def progressive_nn_descent(data, n_neighbors, rng_state, max_candidates, kernel, n_iters,
                           delta, leaf_array, n_threads, verbose=False,
                           approx_iters=APPROX_ITERS, approx_width=APPROX_WIDTH,
                           exact_iters=None, codes=None, propagation_width=0,
                           leaders=False, quantized=True):
    """NN-descent with the leaf join and up to ``approx_iters`` iterations (None:
    until convergence) on SQ8 codes, with heaps ``approx_width`` times wider,
    then float32 to convergence (or for at most ``exact_iters`` iterations).

    Leader initialization shares the same driver. With quantized=False it
    starts directly in float32 and there is no precision handoff.

    Returns the deheap-sorted ``(indices, distances)`` graph, with exact distances.
    """
    if not leaders and not quantized:
        raise ValueError("float-only initialization requires leader leaves")
    if leaders and kernel != KERNEL_ALT_DOT:
        raise ValueError("leader leaves require a normalized dot-product kernel")
    n = data.shape[0]
    k = n_neighbors
    # Rescoring reads k slots per row, including padding on tiny datasets.
    # Only the additional approximate candidates are limited by n - 1.
    width = max(k, min(n - 1, int(round(approx_width * k)))) if quantized else k
    if kernel == KERNEL_SQEUCLIDEAN:
        join_candidates = _join_candidates_sqeuclidean
        join_leaves = _join_leaves_sqeuclidean
        join_leaves_direct = _join_leaves_direct_sqeuclidean
        rescore = _rescore_sqeuclidean
    else:
        join_candidates = _join_candidates_alternative_dot
        join_leaves = _join_leaves_alternative_dot
        join_leaves_direct = _join_leaves_direct_alternative_dot
        rescore = _rescore_alternative_dot

    if quantized:
        codes, weights, meta = encode_sq8_build(data, kernel, codes)
        lines = default_prefetch_lines(codes)
    heap = make_heap(n, width)
    offsets = np.zeros((n_threads, n_threads + 1), dtype=np.int64)
    n_updates = np.zeros(n_threads, dtype=np.int32)

    if leaders:
        if quantized:
            leader_join.join_leaves(heap, leaf_array, n_threads, sq8=(codes, weights, meta, lines))
        else:
            leader_join.join_leaves(heap, leaf_array, n_threads, data=data)
    elif len(tree_ranges := leaf_tree_ranges(leaf_array, n)):
        join_leaves_direct(tree_ranges, leaf_array, heap[0], heap[1], heap[2], codes,
                           weights, meta, lines)
    else:
        # Overlapping or incomplete partitions still need buffered writes.
        leaf_block_size = n_threads * 64
        max_leaf = leaf_array.shape[1]
        per_thread = int(leaf_block_size * max_leaf * (max_leaf - 1) / (2 * n_threads)) + 1
        updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
        sorted_updates = np.empty((n_threads, 2 * per_thread, 3), dtype=np.float32)
        for b in range(leaf_array.shape[0] // leaf_block_size + 1):
            block = leaf_array[b * leaf_block_size : (b + 1) * leaf_block_size]
            join_leaves(updates, n_updates, block, heap[1], codes, weights, meta, lines,
                        n_threads)
            _apply(heap, updates, n_updates, sorted_updates, offsets, n, n_threads)
        del updates, sorted_updates
    if n > 1:
        _init_random_exact(width, data, heap, rng_state, kernel)

    # NN-descent; workspace sized for the wider approximate heap
    block_size = 16384
    leaves = leaf_order(leaf_array, n)
    rows = min(block_size, n) // n_threads + 1
    per_thread = rows * (max_candidates * (3 * max_candidates - 1) // 2)
    updates = np.empty((n_threads, per_thread, 3), dtype=np.float32)
    if n_threads > 1:
        sorted_updates = np.empty((n_threads, 2 * per_thread, 3), dtype=np.float32)
    else:
        sorted_updates = np.empty((1, 1, 3), dtype=np.float32)

    def reservoir(dtype, fill):
        values = _aligned_empty((n, max_candidates), dtype)
        values.fill(fill)
        return values

    new_i, old_i = reservoir(np.int32, -1), reservoir(np.int32, -1)
    new_p, old_p = reservoir(np.float32, np.inf), reservoir(np.float32, np.inf)
    active = np.ones(n, dtype=np.uint8)
    degree = min(propagation_width or width, width)
    reverse_dst = np.empty(n * degree, dtype=np.int32)
    reverse_src = np.empty_like(reverse_dst)
    bucket_bounds = np.zeros((n_threads, n_threads + 1), dtype=np.int64)

    def to_exact(heap):
        """The k nearest of each row's approximate heap, by exact distance."""
        out_i = np.empty((n, k), dtype=np.int32)
        out_d = np.empty((n, k), dtype=np.float32)
        out_f = np.empty((n, k), dtype=np.uint8)
        rescore(heap[0], heap[2], data, k, leaves, out_i, out_d, out_f, n_threads,
                default_prefetch_lines(data))
        _renew_disordered_rows(heap[0], heap[1], out_i, out_d, out_f, MAX_DISORDER)
        members, starts = duplicate_groups(data)
        if members.shape[0]:
            _link_duplicates(out_i, out_d, out_f, data, members, starts, kernel)
        return out_i, out_d, out_f

    if approx_iters is None:
        approx_iters = n_iters
    approximate = quantized
    # Leaf masks are valid only at the precision used to score the leaves.
    # The packed new and old lists must fit a single 64-bit position mask.
    memberships = None
    if leaders and max_candidates <= 32 and n_iters:
        memberships = leader_join.leaf_memberships(leaf_array, n)
        scratch = np.zeros((n_threads, leader_join.N_BINS), np.uint64)
    cap = CANDIDATE_CAP_MULTIPLIER * max_candidates
    if leaders:
        cap = min(cap, CANDIDATE_CAP_MULTIPLIER * (propagation_width or k))
    n_exact = 0
    for it in range(n_iters):
        if approximate and it >= approx_iters:
            if verbose:
                print("\t Switching to exact distances")
            heap = to_exact(heap)
            approximate = False
            del codes, weights, meta
        if memberships is not None and (it >= leader_join.FILTER_ROUNDS or approximate != quantized):
            memberships = scratch = None
        if not approximate:
            if exact_iters is not None and n_exact >= exact_iters:
                break
            n_exact += 1
        if verbose:
            print("\t", it + 1, " / ", n_iters, "(sq8)" if approximate else "")
        new_c, old_c = build_candidates_owner(
            heap, max_candidates, rng_state, n_threads, new_i, new_p, old_i, old_p, active,
            reverse_dst, reverse_src, bucket_bounds,
            cap,
            np.int64(it + 1) * np.int64(7919) + rng_state[0], propagation_width,
        )
        order = candidate_order(active, leaves, it)
        c = 0
        for s in range(0, len(order), block_size):
            block = order[s : s + block_size]
            if memberships is not None:
                if approximate:
                    leader_join.join_sq8(updates, n_updates, new_c, old_c, heap[1], codes,
                                         weights, meta, lines, block, memberships, scratch)
                else:
                    leader_join.join_float(updates, n_updates, new_c, old_c, heap[1], data,
                                           data, data, 0, block, memberships, scratch)
            elif approximate:
                join_candidates(updates, n_updates, new_c, old_c, heap[1], codes,
                                weights, meta, lines, n_threads, block)
            else:
                generate_graph_update_array_batched(updates, n_updates, new_c, old_c,
                                                    heap, data, kernel, n_threads, block)
            c += _apply(heap, updates, n_updates, sorted_updates, offsets, n, n_threads)
        # Approximate update counts do not reflect exact convergence: only stop
        # early once on exact distances (converging on the codes just switches).
        if c <= delta * k * n:
            if approximate:
                approx_iters = it + 1
                continue
            if verbose:
                print("\tStopping threshold met -- exiting after", it + 1, "iterations")
            break

    if approximate:
        heap = to_exact(heap)
    return deheap_sort(heap[0], heap[1])
