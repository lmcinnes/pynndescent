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

from pynndescent.distances import alternative_dot, squared_euclidean
from pynndescent.integer_dot import (
    MAX_CODE_BYTES,
    dot4_u4,
    dot4_u8,
    dot4x4_u4,
    dot4x4_u8,
    dot_u4,
    dot_u8,
)
from pynndescent.kernels import (
    KERNEL_ALT_DOT,
    KERNEL_SQEUCLIDEAN,
    _emit,
    _emit_to,
    _four_alt_dot,
    _four_sqeuclidean,
    alt_dot_from_dot,
    generate_graph_update_array_batched,
)
from pynndescent.quantized_search import (
    _code_statistics,
    _encode_sq4,
    _encode_sq8,
    quantizer_from_ranges,
    _integer_query,
    code_layout_scales,
)
from pynndescent.search import default_prefetch_lines
from pynndescent.utils import (
    apply_graph_update_array,
    apply_sorted_graph_update_array,
    build_candidates_owner,
    deheap_sort,
    leaf_tree_ranges,
    make_heap,
    prefetch_element,
    prefetch_row,
    sort_updates_by_block,
    tau_rand_int,
    checked_flagged_heap_push,
    CANDIDATE_CAP_MULTIPLIER,
)

# Below this many features the faster SQ8 distances do not pay for the wider
# approximate heaps (at 256 features the build was 11-15% slower).
MIN_DIMENSION = 512
APPROX_WIDTH = 1.25
# SQ8 iterations before switching to float32; None runs them until the update
# count converges on the codes (bounded by n_iters).
APPROX_ITERS = None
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
    buffer = np.empty(n_bytes + CACHE_LINE, dtype=np.uint8)
    offset = -buffer.ctypes.data % CACHE_LINE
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


# --------------------------------------------------------------------------
# Packed SQ4 codes (lmcinnes/rinnd#10)
# --------------------------------------------------------------------------

# SQ4 code ranges span these sample quantiles of each feature.
SQ4_CLIP_QUANTILE = 0.003
# The query is modelled halfway from the centre to the candidate (below).
SQ4_BETA = np.float32(0.5)


def sq4_approximate_width(n_neighbors, n_points):
    """SQ4 heaps keep a few more slots near the cutoff: k + ceil(k / 3)."""
    return min(max(n_points - 1, n_neighbors), n_neighbors + -(-n_neighbors // 3))


@numba.njit(parallel=True, cache=True)
def _sq4_code_means(codes, dim, n_chunks):
    """Mean code of each feature of packed 4-bit codes."""
    n = codes.shape[0]
    chunk = (n + n_chunks - 1) // n_chunks
    sums = np.zeros((n_chunks, dim), dtype=np.float64)
    for c in numba.prange(n_chunks):
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            for j in range(dim):
                sums[c, j] += (codes[i, j >> 1] >> (4 * (j & 1))) & 15
    means = np.empty(dim, dtype=np.float32)
    for j in range(dim):
        means[j] = np.float32(sums[:, j].sum() / max(n, 1))
    return means


@numba.njit(parallel=True, cache=True, fastmath=False)
def _sq4_row_queries(data, codes, lo, scales, means, l2, weights, meta, n_chunks):
    """Each row as centred int8 query weights for packed 4-bit codes, with a
    record such that the code distance of rows p and q is
    ``meta[p, 1] + meta[p, 2] * <w_p, c_q> + meta[q, 0]``.

    Both endpoints are centred on the decoded mean m, which removes the shared
    mean from the dot product's error. Only the candidate q is coarsely
    quantized (q_hat = q + e_q); modelling the query p as halfway from m to q
    leaves an error of about ``SQ4_BETA * (q - m) . e_q``, which q's own term
    corrects for at no cost per pair. A ranking heuristic: the graph's final
    distances are exact. Weights for squared euclidean, or for ``1 - dot``
    (alternative dot, on unit rows).
    """
    n, dim = data.shape
    center = np.empty(dim, dtype=np.float32)
    for j in range(dim):
        center[j] = lo[j] + scales[j] * means[j]
    factor = np.float32(2.0) if l2 else np.float32(1.0)
    chunk = (n + n_chunks - 1) // n_chunks
    for c in numba.prange(n_chunks):
        u = np.empty(dim, dtype=np.float32)
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            max_abs = np.float32(0.0)
            norm = np.float32(0.0)
            base = np.float32(0.0)
            error = np.float32(0.0)
            for j in range(dim):
                x = data[i, j]
                delta = x - center[j]
                code = (codes[i, j >> 1] >> (4 * (j & 1))) & 15
                decoded = lo[j] + scales[j] * np.float32(code)
                u[j] = delta * scales[j]
                max_abs = max(max_abs, abs(u[j]))
                error += delta * (decoded - x)
                if l2:
                    norm += delta * delta
                    base += delta * (lo[j] - center[j])
                else:
                    norm -= center[j] * x
                    base += delta * lo[j]
            step = max_abs / np.float32(127.0) if max_abs > 0 else np.float32(1.0)
            inverse = np.float32(1.0) / step
            correction = np.float32(0.0)
            for j in range(dim):
                r = np.float32(np.rint(min(np.float32(127.0), max(np.float32(-127.0), u[j] * inverse))))
                weights[i, j & 1, j >> 1] = np.int8(r)
                correction += (step * r - u[j]) * means[j]
            meta[i, 0] = norm + factor * SQ4_BETA * error
            meta[i, 1] = (norm if l2 else np.float32(1.0)) + factor * (correction - base)
            meta[i, 2] = -factor * step
            meta[i, 3] = np.float32(0.0)


def encode_sq4_build(data, kernel):
    """(codes, weights, meta) of packed 4-bit codes for the approximate phase:
    two features per byte (low nibble first), rows padded to cache lines;
    weights (n, 2, width) of low- and high-nibble planes."""
    n, dim = data.shape
    rows = np.sort(np.random.default_rng(0).choice(n, min(n, CLIP_SAMPLE), replace=False))
    lo, hi = _column_quantiles(np.ascontiguousarray(data[rows]), SQ4_CLIP_QUANTILE)
    lo, scales = quantizer_from_ranges(lo, hi, 4)
    n_bytes = (dim + 1) // 2
    width = -(-n_bytes // CACHE_LINE) * CACHE_LINE
    codes = _aligned_empty((n, width), np.uint8)
    codes[:, n_bytes:] = 0
    _encode_sq4(data, lo, (np.float32(1.0) / scales).astype(np.float32), codes[:, :n_bytes])
    weights = _aligned_empty((n, 2, width), np.int8)
    weights[:] = 0
    meta = _aligned_empty((n, 4), np.float32)
    n_chunks = 4 * numba.get_num_threads()
    means = _sq4_code_means(codes, dim, n_chunks)
    _sq4_row_queries(data, codes, lo, scales, means, kernel == KERNEL_SQEUCLIDEAN, weights,
                     meta, n_chunks)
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


# The distance of an integer code sum is computed without fastmath, so every
# join (tiled or not) rounds it the same way; with fastmath LLVM may reorder it
# differently in each context, and the heaps then differ by ulps. fastmath is
# set explicitly: numba otherwise inherits it from the (fastmath) caller that
# first compiles the function, so the cached code depends on that caller.
@numba.njit(cache=True, fastmath=False)
def _sq8_sqeuclidean(off, sc, s, norm_q):
    return (off + sc * np.float32(s)) + norm_q


@numba.njit(cache=True, fastmath=False)
def _sq8_alt_dot(off, sc, s):
    return alt_dot_from_dot(np.float32(1.0) - (off + sc * np.float32(s)))


@numba.njit(cache=True, fastmath=False)
def _sq4_alt_dot(off, sc, s, norm_q):
    # SQ4 keeps a candidate term for dot distances too (see _sq4_row_queries)
    return alt_dot_from_dot(np.float32(1.0) - ((off + sc * np.float32(s)) + norm_q))


@numba.njit(inline="always")
def _code_distance(kernel, bits, off, sc, s, norm_q):
    if kernel == KERNEL_SQEUCLIDEAN:
        return _sq8_sqeuclidean(off, sc, s, norm_q)
    if bits == 4:
        return _sq4_alt_dot(off, sc, s, norm_q)
    return _sq8_alt_dot(off, sc, s)


@numba.njit(inline="always")
def _to_distance(kernel, bits, off, sc, s, meta, q):
    return _code_distance(kernel, bits, off, sc, s, meta[q, 0])


# Integer dots of a point's weights with code rows, for 8-bit codes (weights
# (1, width)) or packed 4-bit codes (weights (2, width): low and high nibble
# planes). bits is a literal in every entry point, so the choice folds away.
@numba.njit(inline="always")
def _dot1(bits, codes, q, w):
    if bits == 4:
        return dot_u4(codes, q, w)
    return dot_u8(codes, q, w)


@numba.njit(inline="always")
def _dot4(bits, codes, q0, q1, q2, q3, w):
    if bits == 4:
        return dot4_u4(codes, q0, q1, q2, q3, w)
    return dot4_u8(codes, q0, q1, q2, q3, w)


@numba.njit(inline="always")
def _dot4x4(bits, codes, q0, q1, q2, q3, w0, w1, w2, w3):
    if bits == 4:
        return dot4x4_u4(codes, q0, q1, q2, q3, w0, w1, w2, w3)
    return dot4x4_u8(codes, q0, q1, q2, q3, w0, w1, w2, w3)


@numba.njit(inline="always", fastmath=True, boundscheck=False)
def _join_row(update_array, t, idx, max_updates, p, thresh_p, cands, start, heap_d, codes,
              weights, meta, kernel, bits):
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
            s0, s1, s2, s3 = _dot4(bits, codes, q0, q1, q2, q3, w)
            d0 = _to_distance(kernel, bits, off, sc, s0, meta, q0)
            d1 = _to_distance(kernel, bits, off, sc, s1, meta, q1)
            d2 = _to_distance(kernel, bits, off, sc, s2, meta, q2)
            d3 = _to_distance(kernel, bits, off, sc, s3, meta, q3)
            idx = _emit(update_array, t, idx, p, q0, d0, thresh_p, heap_d)
            idx = _emit(update_array, t, idx, p, q1, d1, thresh_p, heap_d)
            idx = _emit(update_array, t, idx, p, q2, d2, thresh_p, heap_d)
            idx = _emit(update_array, t, idx, p, q3, d3, thresh_p, heap_d)
            k += 4
        else:
            q = cands[k]
            if q >= 0 and q != p:
                s = _dot1(bits, codes, q, w)
                d = _to_distance(kernel, bits, off, sc, s, meta, q)
                idx = _emit(update_array, t, idx, p, q, d, thresh_p, heap_d)
            k += 1
    return idx


@numba.njit(inline="always")
def _prefetch_point(codes, weights, meta, q, lines, with_weights, bits):
    prefetch_row(codes, q, lines)
    prefetch_element(meta, q, 0)
    if with_weights:
        prefetch_row(weights[q], 0, lines)
        if bits == 4:
            prefetch_row(weights[q], 1, lines)


# Local joins score strips of TILE_ROWS points against four targets at a time
# (dot4x4_u8): each 64-byte chunk of a target's codes is loaded once for four
# points. The integer sums are exact, so updates are emitted from them in the
# order (and with the distances) of the per-point loops.
TILE_ROWS = 4


@numba.njit(inline="always", boundscheck=False)
def _tile_sums(codes, weights, p0, p1, p2, p3, cands, start, end, sums, bits):
    """sums[u, c] = <weights[p_u], codes[cands[c]]> for c in [start, end)."""
    w0 = weights[p0]
    w1 = weights[p1]
    w2 = weights[p2]
    w3 = weights[p3]
    c = start
    while c + 4 <= end:
        s = _dot4x4(bits, codes, cands[c], cands[c + 1], cands[c + 2], cands[c + 3],
                      w0, w1, w2, w3)
        sums[0, c] = s[0]
        sums[0, c + 1] = s[1]
        sums[0, c + 2] = s[2]
        sums[0, c + 3] = s[3]
        sums[1, c] = s[4]
        sums[1, c + 1] = s[5]
        sums[1, c + 2] = s[6]
        sums[1, c + 3] = s[7]
        sums[2, c] = s[8]
        sums[2, c + 1] = s[9]
        sums[2, c + 2] = s[10]
        sums[2, c + 3] = s[11]
        sums[3, c] = s[12]
        sums[3, c + 1] = s[13]
        sums[3, c + 2] = s[14]
        sums[3, c + 3] = s[15]
        c += 4
    while c < end:
        q = cands[c]
        sums[0, c] = _dot1(bits, codes, q, w0)
        sums[1, c] = _dot1(bits, codes, q, w1)
        sums[2, c] = _dot1(bits, codes, q, w2)
        sums[3, c] = _dot1(bits, codes, q, w3)
        c += 1


@numba.njit(inline="always", boundscheck=False)
def _strip_sums(codes, weights, points, s, end, sums, bits):
    """Sums of points[s:s+4] with each later entry of points[:end]: the pairs
    within the strip, then the rest in 4x4 tiles."""
    for u in range(TILE_ROWS - 1):
        w = weights[points[s + u]]
        for v in range(u + 1, TILE_ROWS):
            sums[u, s + v] = _dot1(bits, codes, points[s + v], w)
    _tile_sums(codes, weights, points[s], points[s + 1], points[s + 2], points[s + 3],
               points, s + TILE_ROWS, end, sums, bits)


@numba.njit(inline="always", fastmath=True, boundscheck=False)
def _emit_sums(update_array, t, idx, max_updates, p, thresh_p, cands, sums, start, end,
               thresholds, norms, meta, kernel, bits):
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
            d = _code_distance(kernel, bits, off, sc, sums[c], norms[c])
            idx = _emit_to(update_array, t, idx, p, q, d, thresh_p, thresholds[c])
    return idx


@numba.njit(inline="always")
def _gather(cands, n, heap_d, meta, thresholds, norms, kernel, bits):
    """Heap thresholds (and candidate terms: code norms) of cands[:n]; neither
    changes while updates are generated."""
    for c in range(n):
        q = cands[c]
        thresholds[c] = heap_d[q, 0]
        if kernel == KERNEL_SQEUCLIDEAN or bits == 4:
            norms[c] = meta[q, 0]


@numba.njit(inline="always")
def _compact(row, out):
    """The non-negative entries of row, in order, into out; returns their count."""
    m = 0
    for j in range(row.shape[0]):
        if row[j] >= 0:
            out[m] = row[j]
            m += 1
    return m


@numba.njit(inline="always", fastmath=True,
            locals={"p": numba.int32, "thresh_p": numba.float32})
def _join_candidates_thread(t, update_array, new_block, old_block, heap_d, codes, weights,
                            meta, lines, rows_per_thread, kernel, bits):
    block_size = new_block.shape[0]
    max_new = new_block.shape[1]
    max_old = old_block.shape[1]
    max_updates = update_array.shape[1]
    new_c = np.empty(max_new, dtype=np.int32)
    old_c = np.empty(max_old, dtype=np.int32)
    new_sums = np.empty((TILE_ROWS, max_new), dtype=np.int32)
    old_sums = np.empty((TILE_ROWS, max_old), dtype=np.int32)
    new_thresholds = np.empty(max_new, dtype=np.float32)
    old_thresholds = np.empty(max_old, dtype=np.float32)
    new_norms = np.empty(max_new, dtype=np.float32)
    old_norms = np.empty(max_old, dtype=np.float32)
    idx = 0
    for r in range(rows_per_thread):
        i = t * rows_per_thread + r
        if i >= block_size or idx >= max_updates:
            break
        # Row i's candidates are joined all-pairs: fetch them once up front.
        for j in range(max_new):
            q = new_block[i, j]
            if q >= 0:
                _prefetch_point(codes, weights, meta, q, lines, True, bits)
        for j in range(max_old):
            q = old_block[i, j]
            if q >= 0:
                _prefetch_point(codes, weights, meta, q, lines, False, bits)
        # The local join on the compacted lists, which hold the same points
        # in the same order: tiled strips of new points, then any leftovers.
        n_new = _compact(new_block[i], new_c)
        n_old = _compact(old_block[i], old_c)
        if n_new >= TILE_ROWS:
            _gather(new_c, n_new, heap_d, meta, new_thresholds, new_norms, kernel, bits)
            _gather(old_c, n_old, heap_d, meta, old_thresholds, old_norms, kernel, bits)
        s = 0
        while s + TILE_ROWS <= n_new and idx < max_updates:
            _strip_sums(codes, weights, new_c, s, n_new, new_sums, bits)
            _tile_sums(codes, weights, new_c[s], new_c[s + 1], new_c[s + 2], new_c[s + 3],
                       old_c, 0, n_old, old_sums, bits)
            for u in range(TILE_ROWS):
                p = new_c[s + u]
                thresh_p = new_thresholds[s + u]
                idx = _emit_sums(update_array, t, idx, max_updates, p, thresh_p, new_c,
                                 new_sums[u], s + u + 1, n_new, new_thresholds, new_norms,
                                 meta, kernel, bits)
                idx = _emit_sums(update_array, t, idx, max_updates, p, thresh_p, old_c,
                                 old_sums[u], 0, n_old, old_thresholds, old_norms, meta,
                                 kernel, bits)
            s += TILE_ROWS
        for j in range(s, n_new):
            if idx >= max_updates:
                break
            p = new_c[j]
            thresh_p = heap_d[p, 0]
            idx = _join_row(update_array, t, idx, max_updates, p, thresh_p, new_c[:n_new],
                            j + 1, heap_d, codes, weights, meta, kernel, bits)
            idx = _join_row(update_array, t, idx, max_updates, p, thresh_p, old_c[:n_old],
                            0, heap_d, codes, weights, meta, kernel, bits)
    return idx


@numba.njit(inline="always", fastmath=True,
            locals={"p": numba.int32, "thresh_p": numba.float32})
def _join_candidates_thread_untiled(t, update_array, new_block, old_block, heap_d, codes,
                                    weights, meta, lines, rows_per_thread, kernel, bits):
    block_size = new_block.shape[0]
    max_new = new_block.shape[1]
    max_updates = update_array.shape[1]
    idx = 0
    for r in range(rows_per_thread):
        i = t * rows_per_thread + r
        if i >= block_size or idx >= max_updates:
            break
        # Row i's candidates are joined all-pairs: fetch them once up front.
        for j in range(max_new):
            q = new_block[i, j]
            if q >= 0:
                _prefetch_point(codes, weights, meta, q, lines, True, bits)
        for j in range(old_block.shape[1]):
            q = old_block[i, j]
            if q >= 0:
                _prefetch_point(codes, weights, meta, q, lines, False, bits)
        for j in range(max_new):
            if idx >= max_updates:
                break
            p = new_block[i, j]
            if p < 0:
                continue
            thresh_p = heap_d[p, 0]
            idx = _join_row(update_array, t, idx, max_updates, p, thresh_p, new_block[i],
                            j + 1, heap_d, codes, weights, meta, kernel, bits)
            idx = _join_row(update_array, t, idx, max_updates, p, thresh_p, old_block[i], 0,
                            heap_d, codes, weights, meta, kernel, bits)
    return idx


@numba.njit(inline="always", fastmath=True,
            locals={"p": numba.int32, "thresh_p": numba.float32})
def _join_leaves_thread(t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
                        leaves_per_thread, kernel, bits):
    n_leaves = leaf_block.shape[0]
    max_updates = update_array.shape[1]
    idx = 0
    for leaf in range(t * leaves_per_thread, min(n_leaves, (t + 1) * leaves_per_thread)):
        row = leaf_block[leaf]
        length = row.shape[0]
        for i in range(row.shape[0]):
            if row[i] < 0:
                length = i
                break
        row = row[:length]
        for i in range(length):
            _prefetch_point(codes, weights, meta, row[i], lines, True, bits)
        for i in range(length - 1):
            p = row[i]
            idx = _join_row(update_array, t, idx, max_updates, p, heap_d[p, 0], row, i + 1,
                            heap_d, codes, weights, meta, kernel, bits)
    return idx


# The metric and code width are literals in each entry point (not arguments),
# so the per-distance branches on them fold away; dispatching on the metric at
# run time costs the integer kernels ~20ns per distance.


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_candidates_sqeuclidean(update_array, n_updates_per_thread, new_block, old_block,
                          heap_d, codes, weights, meta, lines, n_threads):
    rows_per_thread = new_block.shape[0] // n_threads + 1
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_candidates_thread(
            t, update_array, new_block, old_block, heap_d, codes, weights, meta, lines,
            rows_per_thread, 1, 8,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_sqeuclidean(update_array, n_updates_per_thread, leaf_block, heap_d, codes,
                      weights, meta, lines, n_threads):
    leaves_per_thread = (leaf_block.shape[0] + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_leaves_thread(
            t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
            leaves_per_thread, 1, 8,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_candidates_alternative_dot(update_array, n_updates_per_thread, new_block, old_block,
                          heap_d, codes, weights, meta, lines, n_threads):
    rows_per_thread = new_block.shape[0] // n_threads + 1
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_candidates_thread(
            t, update_array, new_block, old_block, heap_d, codes, weights, meta, lines,
            rows_per_thread, 2, 8,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_alternative_dot(update_array, n_updates_per_thread, leaf_block, heap_d, codes,
                      weights, meta, lines, n_threads):
    leaves_per_thread = (leaf_block.shape[0] + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_leaves_thread(
            t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
            leaves_per_thread, 2, 8,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_candidates_sq4_sqeuclidean(update_array, n_updates_per_thread, new_block, old_block,
                          heap_d, codes, weights, meta, lines, n_threads):
    rows_per_thread = new_block.shape[0] // n_threads + 1
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_candidates_thread(
            t, update_array, new_block, old_block, heap_d, codes, weights, meta, lines,
            rows_per_thread, 1, 4,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_sq4_sqeuclidean(update_array, n_updates_per_thread, leaf_block, heap_d, codes,
                      weights, meta, lines, n_threads):
    leaves_per_thread = (leaf_block.shape[0] + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_leaves_thread(
            t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
            leaves_per_thread, 1, 4,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_candidates_sq4_alternative_dot(update_array, n_updates_per_thread, new_block, old_block,
                          heap_d, codes, weights, meta, lines, n_threads):
    rows_per_thread = new_block.shape[0] // n_threads + 1
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_candidates_thread(
            t, update_array, new_block, old_block, heap_d, codes, weights, meta, lines,
            rows_per_thread, 2, 4,
        )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_sq4_alternative_dot(update_array, n_updates_per_thread, leaf_block, heap_d, codes,
                      weights, meta, lines, n_threads):
    leaves_per_thread = (leaf_block.shape[0] + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        n_updates_per_thread[t] = _join_leaves_thread(
            t, update_array, leaf_block, heap_d, codes, weights, meta, lines,
            leaves_per_thread, 2, 4,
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
def _join_leaf_direct(row, indices, distances, flags, codes, weights, meta, lines, kernel, bits):
    """All pairs of one leaf (``row`` truncated at its first -1), pushed
    straight into both heaps in the order :func:`_join_leaves_thread` emits them."""
    length = row.shape[0]
    for i in range(length):
        _prefetch_point(codes, weights, meta, row[i], lines, True, bits)
    # Tiled strips (see TILE_ROWS); each heap gets its pushes in pair order.
    sums = np.empty((TILE_ROWS, length), dtype=np.int32)
    s = 0
    while s + TILE_ROWS <= length:
        _strip_sums(codes, weights, row, s, length, sums, bits)
        for u in range(TILE_ROWS):
            p = row[s + u]
            off = meta[p, 1]
            sc = meta[p, 2]
            for c in range(s + u + 1, length):
                q = row[c]
                d = _to_distance(kernel, bits, off, sc, sums[u, c], meta, q)
                _push_both(indices, distances, flags, p, q, d)
        s += TILE_ROWS
    for i in range(s, length - 1):
        p = row[i]
        w = weights[p]
        off = meta[p, 1]
        sc = meta[p, 2]
        k = i + 1
        while k < length:
            if k + 4 <= length:
                q0 = row[k]
                q1 = row[k + 1]
                q2 = row[k + 2]
                q3 = row[k + 3]
                s0, s1, s2, s3 = _dot4(bits, codes, q0, q1, q2, q3, w)
                d0 = _to_distance(kernel, bits, off, sc, s0, meta, q0)
                d1 = _to_distance(kernel, bits, off, sc, s1, meta, q1)
                d2 = _to_distance(kernel, bits, off, sc, s2, meta, q2)
                d3 = _to_distance(kernel, bits, off, sc, s3, meta, q3)
                _push_both(indices, distances, flags, p, q0, d0)
                _push_both(indices, distances, flags, p, q1, d1)
                _push_both(indices, distances, flags, p, q2, d2)
                _push_both(indices, distances, flags, p, q3, d3)
                k += 4
            else:
                q = row[k]
                s = _dot1(bits, codes, q, w)
                d = _to_distance(kernel, bits, off, sc, s, meta, q)
                _push_both(indices, distances, flags, p, q, d)
                k += 1


@numba.njit(inline="always")
def _leaf_length(row):
    for i in range(row.shape[0]):
        if row[i] < 0:
            return i
    return row.shape[0]


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_direct_sqeuclidean(tree_ranges, leaf_array, indices, distances, flags, codes,
                             weights, meta, lines):
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            row = leaf_array[leaf]
            _join_leaf_direct(row[: _leaf_length(row)], indices, distances, flags, codes,
                              weights, meta, lines, 1, 8)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_direct_alternative_dot(tree_ranges, leaf_array, indices, distances, flags, codes,
                             weights, meta, lines):
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            row = leaf_array[leaf]
            _join_leaf_direct(row[: _leaf_length(row)], indices, distances, flags, codes,
                              weights, meta, lines, 2, 8)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_direct_sq4_sqeuclidean(tree_ranges, leaf_array, indices, distances, flags, codes,
                             weights, meta, lines):
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            row = leaf_array[leaf]
            _join_leaf_direct(row[: _leaf_length(row)], indices, distances, flags, codes,
                              weights, meta, lines, 1, 4)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _join_leaves_direct_sq4_alternative_dot(tree_ranges, leaf_array, indices, distances, flags, codes,
                             weights, meta, lines):
    for r in range(tree_ranges.shape[0]):
        for leaf in numba.prange(tree_ranges[r, 0], tree_ranges[r, 1]):
            row = leaf_array[leaf]
            _join_leaf_direct(row[: _leaf_length(row)], indices, distances, flags, codes,
                              weights, meta, lines, 2, 4)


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
                if kernel == KERNEL_SQEUCLIDEAN:
                    d0, d1, d2, d3 = _four_sqeuclidean(x, data, row[j], row[j + 1],
                                                       row[j + 2], row[j + 3])
                else:
                    d0, d1, d2, d3 = _four_alt_dot(x, data, row[j], row[j + 1],
                                                   row[j + 2], row[j + 3])
                d[j] = d0
                d[j + 1] = d1
                d[j + 2] = d2
                d[j + 3] = d3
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
                while idx == i:
                    idx = np.abs(tau_rand_int(rng_state)) % data.shape[0]
                if kernel == KERNEL_SQEUCLIDEAN:
                    d = squared_euclidean(data[idx], data[i])
                else:
                    d = alternative_dot(data[idx], data[i])
                checked_flagged_heap_push(heap[1][i], heap[0][i], heap[2][i], d, idx,
                                          np.uint8(1))


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


# Adaptive precision handoff for short vectors (lmcinnes/rinnd#10). After two
# SQ8 rounds, a sample of heaps is rescored exactly; if exact distances would
# promote much of the spare heap width into the top k while the frontier is
# shrinking, the codes have done their job and the build switches to float32.
HANDOFF_SAMPLE_ROWS = 256
HANDOFF_PROMOTION = 0.25
# Rounds of single-pass candidate sampling the adaptive schedule starts with.
HANDOFF_SINGLE_PASS_ROUNDS = 2
# After an early switch with few insertions, re-flag this many of each point's
# nearest rescored neighbours as new so the first float round has work.
REFRESH_EDGES = 3


def handoff_promotions(heap, data, k, kernel):
    """Fraction of the spare heap slots (beyond k, at most k of them) that
    exact distances promote into the top k, over ``HANDOFF_SAMPLE_ROWS``
    evenly spaced full heaps; None if no sampled heap is full. Ties break by
    id. This measures disagreement within the retained lists only."""
    n, width = heap[0].shape
    if width <= k or k == 0:
        return None
    m = min(HANDOFF_SAMPLE_ROWS, n)
    rows = ((2 * np.arange(m, dtype=np.int64) + 1) * n) // (2 * m)
    ids = heap[0][rows]
    full = (ids >= 0).all(axis=1)
    if not full.any():
        return None
    rows, ids, approx = rows[full], ids[full], heap[1][rows][full]
    x = data[rows].astype(np.float64)[:, None, :]
    y = data[ids].astype(np.float64)
    if kernel == KERNEL_SQEUCLIDEAN:
        exact = ((y - x) ** 2).sum(axis=-1)
    else:
        exact = -(y * x).sum(axis=-1)
    moved = 0
    for r in range(rows.shape[0]):
        kept = np.zeros(width, dtype=bool)
        kept[np.lexsort((ids[r], approx[r]))[:k]] = True
        moved += int((~kept[np.lexsort((ids[r], exact[r]))[:k]]).sum())
    return moved / (rows.shape[0] * min(width - k, k))


def _switch_sq8(inserted, slots, promoted):
    """Switch after round two: a shrinking frontier with fewer insertions than
    heap slots, and enough promotions by exact rescoring."""
    return (
        len(inserted) == 2
        and inserted[1] < inserted[0]
        and inserted[1] < slots
        and promoted is not None
        and promoted >= HANDOFF_PROMOTION
    )


def _finish_early(inserted, code_rounds, slots, switched, sq4=False):
    """Stop float refinement early after a two-round code phase whose frontier
    shrank: after an early SQ8 switch once a round's insertions fall to a
    sixth of the heap slots; for SQ4 (which needs a second pass to propagate
    refreshed edges) only on a small, rapidly shrinking tail. Never extends
    the iteration budget."""
    if code_rounds != 2 or len(inserted) <= code_rounds or inserted[1] >= inserted[0]:
        return False
    last = inserted[-1]
    if switched:
        return last <= slots // 6
    return (
        sq4
        and len(inserted) >= code_rounds + 2
        and last <= slots // 200
        and last <= inserted[-2] // 4
    )


def _apply(heap, updates, n_updates, sorted_updates, offsets, n, n_threads):
    if n_threads > 1:
        sort_updates_by_block(updates, n_updates, sorted_updates, offsets, n, n_threads)
        return apply_sorted_graph_update_array(heap, sorted_updates, offsets, n_threads)
    return apply_graph_update_array(heap, updates, n_updates, n_threads)


def progressive_nn_descent(data, n_neighbors, rng_state, max_candidates, kernel, n_iters,
                           delta, leaf_array, n_threads, verbose=False,
                           approx_iters=APPROX_ITERS, approx_width=APPROX_WIDTH,
                           exact_iters=None, codes=None, adaptive_handoff=False,
                           initial_single_pass_rounds=0, stats=None, bits=8):
    """NN-descent with the leaf join and up to ``approx_iters`` iterations (None:
    until convergence) on SQ8 codes, with heaps ``approx_width`` times wider,
    then float32 to convergence (or for at most ``exact_iters`` iterations).

    ``initial_single_pass_rounds`` rounds start with single-pass candidate
    sampling (see :func:`pynndescent.utils.build_candidates_owner`).
    ``adaptive_handoff`` (below ``MIN_DIMENSION`` features with at least three
    iterations) uses two single-pass rounds and decides after the second
    whether to switch to float32 early (:func:`handoff_promotions`). ``stats``,
    a dict, receives per-round insertions and the schedule taken.

    ``bits=4`` runs the approximate phase on packed 4-bit codes
    (:func:`encode_sq4_build`) with heaps ``k + ceil(k / 3)`` wide; below
    ``MIN_DIMENSION`` features it switches to float32 after at most two code
    rounds, re-flagging each point's three nearest rescored neighbours as new
    when single-pass rounds preceded the switch.

    Returns the deheap-sorted ``(indices, distances)`` graph, with exact distances.
    """
    n = data.shape[0]
    k = n_neighbors
    sq4 = bits == 4
    short = data.shape[1] < MIN_DIMENSION
    adaptive_handoff = (
        adaptive_handoff
        and initial_single_pass_rounds == 0
        and data.shape[1] < MIN_DIMENSION
        and n_iters > 2
    )
    if adaptive_handoff:
        initial_single_pass_rounds = HANDOFF_SINGLE_PASS_ROUNDS
    slots = n * k
    inserted = []
    promoted = None
    switched_early = False
    refreshed = 0
    if sq4:
        width = sq4_approximate_width(k, n)
    else:
        width = min(n - 1, max(k, int(round(approx_width * k))))
    if kernel == KERNEL_SQEUCLIDEAN:
        join_candidates = _join_candidates_sq4_sqeuclidean if sq4 else _join_candidates_sqeuclidean
        join_leaves = _join_leaves_sq4_sqeuclidean if sq4 else _join_leaves_sqeuclidean
        join_leaves_direct = (
            _join_leaves_direct_sq4_sqeuclidean if sq4 else _join_leaves_direct_sqeuclidean
        )
        rescore = _rescore_sqeuclidean
    else:
        join_candidates = (
            _join_candidates_sq4_alternative_dot if sq4 else _join_candidates_alternative_dot
        )
        join_leaves = _join_leaves_sq4_alternative_dot if sq4 else _join_leaves_alternative_dot
        join_leaves_direct = (
            _join_leaves_direct_sq4_alternative_dot
            if sq4 else _join_leaves_direct_alternative_dot
        )
        rescore = _rescore_alternative_dot

    if sq4:
        codes, weights, meta = encode_sq4_build(data, kernel)
    else:
        codes, weights, meta = encode_sq8_build(data, kernel, codes)
    lines = default_prefetch_lines(codes)
    heap = make_heap(n, width)
    offsets = np.zeros((n_threads, n_threads + 1), dtype=np.int64)
    n_updates = np.zeros(n_threads, dtype=np.int32)

    # Leaf join on the codes: straight into the heaps when the leaves split
    # into trees (see utils.leaf_tree_ranges), otherwise through updates.
    tree_ranges = leaf_tree_ranges(leaf_array, n)
    if tree_ranges.shape[0] > 0:
        join_leaves_direct(tree_ranges, leaf_array, heap[0], heap[1], heap[2], codes,
                           weights, meta, lines)
    else:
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
    _init_random_exact(width, data, heap, rng_state, kernel)

    # NN-descent; workspace sized for the wider approximate heap
    block_size = 16384
    n_blocks = n // block_size
    per_thread = int((max_candidates**2 + max_candidates * (max_candidates - 1) / 2)
                     * block_size / n_threads) + 1024
    updates = np.empty((n_threads, per_thread, 3), dtype=np.float32)
    if n_threads > 1:
        sorted_updates = np.empty((n_threads, 2 * per_thread, 3), dtype=np.float32)
    else:
        sorted_updates = np.empty((1, 1, 3), dtype=np.float32)
    new_i = np.full((n, max_candidates), -1, dtype=np.int32)
    new_p = np.full((n, max_candidates), np.inf, dtype=np.float32)
    old_i = np.full((n, max_candidates), -1, dtype=np.int32)
    old_p = np.full((n, max_candidates), np.inf, dtype=np.float32)
    active = np.ones(n, dtype=np.uint8)
    reverse_dst = np.empty(n * width, dtype=np.int32)
    reverse_src = np.empty(n * width, dtype=np.int32)
    bucket_bounds = np.zeros((n_threads, n_threads + 1), dtype=np.int64)

    if approx_iters is None:
        approx_iters = n_iters
    # Short SQ4 builds switch while many edges are still new: exact joins are
    # cheap there, and the coarser codes leave more to refine.
    switch_early = sq4 and short
    if switch_early:
        approx_iters = min(approx_iters, 2)
    approximate = True
    n_exact = 0
    code_rounds = 0
    for it in range(n_iters):
        if approximate and it >= approx_iters:
            if verbose:
                print("\t Switching to exact distances")
            out_i = np.empty((n, k), dtype=np.int32)
            out_d = np.empty((n, k), dtype=np.float32)
            out_f = np.empty((n, k), dtype=np.uint8)
            rescore(heap[0], heap[2], data, k, leaf_order(leaf_array, n), out_i, out_d,
                    out_f, n_threads, default_prefetch_lines(data))
            sparse_sq8 = (
                adaptive_handoff and not sq4 and it <= initial_single_pass_rounds
                and inserted[-1] < n
            )
            if sparse_sq8 or (switch_early and initial_single_pass_rounds > 0):
                # Single-pass rounds left few new edges: restart refinement
                # from each point's nearest rescored neighbours (the heap is
                # laid out in descending order).
                refreshed = min(REFRESH_EDGES, k)
                for j in range(refreshed):
                    out_f[:, k - 1 - j] = out_i[:, k - 1 - j] >= 0
            heap = (out_i, out_d, out_f)
            approximate = False
            del codes, weights, meta
        if not approximate:
            if exact_iters is not None and n_exact >= exact_iters:
                break
            n_exact += 1
        if verbose:
            print("\t", it + 1, " / ", n_iters, "(sq8)" if approximate else "")
        new_c, old_c = build_candidates_owner(
            heap, max_candidates, rng_state, n_threads, new_i, new_p, old_i, old_p, active,
            reverse_dst, reverse_src, bucket_bounds,
            CANDIDATE_CAP_MULTIPLIER * max_candidates,
            np.int64(it + 1) * np.int64(7919) + rng_state[0],
            it < initial_single_pass_rounds,
        )
        c = 0
        for b in range(n_blocks + 1):
            s, e = b * block_size, min(n, (b + 1) * block_size)
            if approximate:
                join_candidates(updates, n_updates, new_c[s:e], old_c[s:e], heap[1], codes,
                                weights, meta, lines, n_threads)
            else:
                generate_graph_update_array_batched(updates, n_updates, new_c[s:e],
                                                    old_c[s:e], heap, data, kernel,
                                                    n_threads)
            c += _apply(heap, updates, n_updates, sorted_updates, offsets, n, n_threads)
        inserted.append(c)
        if approximate:
            code_rounds += 1
            if adaptive_handoff and not sq4 and code_rounds == 2:
                promoted = handoff_promotions(heap, data, k, kernel)
                if _switch_sq8(inserted, slots, promoted):
                    switched_early = True
                    approx_iters = it + 1
                    continue
        elif adaptive_handoff and _finish_early(inserted, code_rounds, slots,
                                                switched_early, sq4):
            if verbose:
                print("\tAdaptive handoff: refinement converged after", it + 1, "iterations")
            break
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
        out_i = np.empty((n, k), dtype=np.int32)
        out_d = np.empty((n, k), dtype=np.float32)
        out_f = np.empty((n, k), dtype=np.uint8)
        rescore(heap[0], heap[2], data, k, leaf_order(leaf_array, n), out_i, out_d, out_f,
                n_threads, default_prefetch_lines(data))
        heap = (out_i, out_d, out_f)
    if stats is not None:
        stats.update(
            progressive_bits=bits, approximate_width=width, approximate_iterations=code_rounds,
            inserted=inserted, adaptive_handoff=adaptive_handoff,
            initial_single_pass_rounds=initial_single_pass_rounds,
            handoff_promoted_fraction=promoted, handoff_early_switch=switched_early,
            rescore_refresh=refreshed,
        )
    return deheap_sort(heap[0], heap[1])
