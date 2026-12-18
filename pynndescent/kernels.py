"""Specialised distance kernels for index construction.

The generic construction code calls ``dist(x, y)`` one pair at a time. For the
two most common dense metric families this module provides a 1x4 kernel for
the NN-descent local join that compares one point against four candidates at
once, sharing the loads of the first point. It is written as a plain loop so
that numba/LLVM vectorises it along the feature dimension. Results agree with
the pairwise kernels up to floating point reassociation (differences at the
level of a few ULPs).

Kernel ids
----------
0 : generic -- use the pairwise ``dist`` function
1 : squared euclidean (``distances.squared_euclidean``)
2 : alternative dot (``distances.alternative_dot``), i.e. -log2(<x, y>)
3 : proxy inner product query (``distances.proxy_inner_product_query``), used
    only by graph search
"""
import numpy as np
import numba

from pynndescent.distances import squared_euclidean, alternative_dot
from pynndescent.integer_dot import dot4x4_u8, dot_u8
from pynndescent.utils import int32_bits_as_float32

FLOAT32_MAX = np.finfo(np.float32).max

KERNEL_GENERIC = 0
KERNEL_SQEUCLIDEAN = 1
KERNEL_ALT_DOT = 2
KERNEL_PROXY_IP_QUERY = 3
# Quantized search of a metric='mips' index (data augmented with sqrt(M**2 - |x|**2),
# queries padded with a zero): squared euclidean distances on the augmented data,
# computed as |q|**2 + M**2 - 2 <q, x> (see quantized_search).
KERNEL_MIPS = 4


def select_kernel(dist, data):
    """Return the specialised kernel id for ``dist`` on ``data``, or 0."""
    if (
        not isinstance(data, np.ndarray)
        or data.ndim != 2
        or data.dtype != np.float32
        or not data.flags.c_contiguous
    ):
        return KERNEL_GENERIC
    if dist is squared_euclidean:
        return KERNEL_SQEUCLIDEAN
    if dist is alternative_dot:
        return KERNEL_ALT_DOT
    return KERNEL_GENERIC


@numba.njit(fastmath=True, inline="always")
def alt_dot_from_dot(r):
    if r <= 0.0:
        return np.float32(FLOAT32_MAX)
    return np.float32(-np.log2(np.float32(r)))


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


@numba.njit(inline="always", boundscheck=False)
def sq8_strip_sums(codes, weights, row, start, end, sums):
    """Score up to four points against the suffix after each in a packed row.

    The caller reads sums[u, c] for start + u < c < end. Keep integer
    sums until emission so both heap writes and updates retain pair order.
    """
    stop = min(start + 4, end)
    for j in range(start, stop):
        w = weights[row[j]]
        for c in range(j + 1, stop):
            sums[j - start, c] = dot_u8(codes, row[c], w)
    if stop == end:
        return

    w0 = weights[row[start]]
    w1 = weights[row[start + 1]]
    w2 = weights[row[start + 2]]
    w3 = weights[row[start + 3]]
    c = stop
    while c + 4 <= end:
        tile = dot4x4_u8(codes, row[c], row[c + 1], row[c + 2], row[c + 3],
                         w0, w1, w2, w3)
        for u in range(4):
            for v in range(4):
                sums[u, c + v] = tile[4 * u + v]
        c += 4
    while c < end:
        q = row[c]
        sums[0, c] = dot_u8(codes, q, w0)
        sums[1, c] = dot_u8(codes, q, w1)
        sums[2, c] = dot_u8(codes, q, w2)
        sums[3, c] = dot_u8(codes, q, w3)
        c += 1


@numba.njit(fastmath=True, inline="always", boundscheck=False)
def _four_sqeuclidean(x, data, q0, q1, q2, q3):
    s0 = s1 = s2 = s3 = np.float32(0.0)
    y0 = data[q0]
    y1 = data[q1]
    y2 = data[q2]
    y3 = data[q3]
    for t in range(x.shape[0]):
        xv = x[t]
        e = xv - y0[t]
        s0 += e * e
        e = xv - y1[t]
        s1 += e * e
        e = xv - y2[t]
        s2 += e * e
        e = xv - y3[t]
        s3 += e * e
    return s0, s1, s2, s3


@numba.njit(fastmath=True, inline="always", boundscheck=False)
def _four_alt_dot(x, data, q0, q1, q2, q3):
    s0 = s1 = s2 = s3 = np.float32(0.0)
    y0 = data[q0]
    y1 = data[q1]
    y2 = data[q2]
    y3 = data[q3]
    for t in range(x.shape[0]):
        xv = x[t]
        s0 += xv * y0[t]
        s1 += xv * y1[t]
        s2 += xv * y2[t]
        s3 += xv * y3[t]
    return (
        alt_dot_from_dot(s0),
        alt_dot_from_dot(s1),
        alt_dot_from_dot(s2),
        alt_dot_from_dot(s3),
    )


@numba.njit(inline="always", fastmath=True)
def dot4x4_float(x, row, a, b):
    """Each input vector feeds four independent float32 reductions."""
    p0, q0 = x[row[a]], x[row[b]]
    p1, q1 = x[row[a + 1]], x[row[b + 1]]
    p2, q2 = x[row[a + 2]], x[row[b + 2]]
    p3, q3 = x[row[a + 3]], x[row[b + 3]]
    s00 = s01 = s02 = s03 = np.float32(0)
    s10 = s11 = s12 = s13 = np.float32(0)
    s20 = s21 = s22 = s23 = np.float32(0)
    s30 = s31 = s32 = s33 = np.float32(0)
    for j in range(x.shape[1]):
        s00 += p0[j] * q0[j]
        s01 += p0[j] * q1[j]
        s02 += p0[j] * q2[j]
        s03 += p0[j] * q3[j]
        s10 += p1[j] * q0[j]
        s11 += p1[j] * q1[j]
        s12 += p1[j] * q2[j]
        s13 += p1[j] * q3[j]
        s20 += p2[j] * q0[j]
        s21 += p2[j] * q1[j]
        s22 += p2[j] * q2[j]
        s23 += p2[j] * q3[j]
        s30 += p3[j] * q0[j]
        s31 += p3[j] * q1[j]
        s32 += p3[j] * q2[j]
        s33 += p3[j] * q3[j]
    return (
        s00,
        s01,
        s02,
        s03,
        s10,
        s11,
        s12,
        s13,
        s20,
        s21,
        s22,
        s23,
        s30,
        s31,
        s32,
        s33,
    )


@numba.njit(fastmath=True, inline="always")
def _emit(update_array, t, idx, p, q, d, dist_thresh_p, heap_distances):
    """Emit the update (p, q, d) for the endpoints whose heaps it can enter.

    Heap thresholds only fall until the update is applied, so a side failing
    ``d < threshold`` now is certain to be rejected then; most emitted updates
    can only enter one heap. Those are written one-sided, as
    ``(target, ~other, d)`` (see :func:`pynndescent.utils.decode_update`), so
    the other endpoint's owner never sorts or reads them.
    """
    return _emit_to(update_array, t, idx, p, q, d, dist_thresh_p, heap_distances[q, 0])


@numba.njit(fastmath=True, inline="always")
def _emit_to(update_array, t, idx, p, q, d, dist_thresh_p, dist_thresh_q):
    """:func:`_emit` with q's heap threshold already read."""
    # Branch-free: the slot at idx is always written (callers guarantee room)
    # and only kept, by advancing idx, when some side can take the update.
    to_p = d < dist_thresh_p
    to_q = d < dist_thresh_q
    target = p if to_p else q
    other = q if to_p else p
    other = other if (to_p and to_q) else ~other
    update_array[t, idx, 0] = int32_bits_as_float32(target)
    update_array[t, idx, 1] = int32_bits_as_float32(other)
    update_array[t, idx, 2] = d
    return idx + (1 if (to_p or to_q) else 0)


@numba.njit(fastmath=True, inline="always")
def _join_row(
    update_array,
    t,
    idx,
    max_updates,
    p,
    data_p,
    dist_thresh_p,
    candidates,
    start,
    heap_distances,
    data,
    kernel,
):
    """Compare p with candidates[start:], four at a time where possible.

    Emits exactly the updates (and in the same order) that the pairwise loop in
    ``generate_graph_update_array`` would, including its capacity cut-off.
    """
    end = candidates.shape[0]
    k = start
    while k < end:
        if idx >= max_updates:
            break
        if (
            k + 4 <= end
            and idx + 4 <= max_updates
            and candidates[k] >= 0
            and candidates[k + 1] >= 0
            and candidates[k + 2] >= 0
            and candidates[k + 3] >= 0
            and candidates[k] != p
            and candidates[k + 1] != p
            and candidates[k + 2] != p
            and candidates[k + 3] != p
        ):
            q0 = candidates[k]
            q1 = candidates[k + 1]
            q2 = candidates[k + 2]
            q3 = candidates[k + 3]
            if kernel == 1:
                d0, d1, d2, d3 = _four_sqeuclidean(data_p, data, q0, q1, q2, q3)
            else:
                d0, d1, d2, d3 = _four_alt_dot(data_p, data, q0, q1, q2, q3)
            idx = _emit(update_array, t, idx, p, q0, d0, dist_thresh_p, heap_distances)
            idx = _emit(update_array, t, idx, p, q1, d1, dist_thresh_p, heap_distances)
            idx = _emit(update_array, t, idx, p, q2, d2, dist_thresh_p, heap_distances)
            idx = _emit(update_array, t, idx, p, q3, d3, dist_thresh_p, heap_distances)
            k += 4
        else:
            q = candidates[k]
            if q >= 0 and q != p:
                if kernel == 1:
                    d = squared_euclidean(data_p, data[q])
                else:
                    d = alternative_dot(data_p, data[q])
                idx = _emit(update_array, t, idx, p, q, d, dist_thresh_p, heap_distances)
            k += 1
    return idx


@numba.njit(inline="always")
def pack_candidates(new, old, row):
    """Stable new then old IDs. A new ID joins the entire suffix after it.

    Reservoirs are heaps, so -1 holes can be anywhere. Keep the two parts
    distinct even when an ID occurs in both (the join skips self pairs).
    """
    n_new = 0
    for q in new:
        if q >= 0:
            row[n_new] = q
            n_new += 1
    end = n_new
    if n_new:
        for q in old:
            if q >= 0:
                row[end] = q
                end += 1
    return n_new, end


@numba.njit(
    parallel=True,
    fastmath=True,
    cache=True,
    locals={"p": numba.int32, "dist_thresh_p": numba.float32},
)
def generate_graph_update_array_batched(
    update_array,
    n_updates_per_thread,
    new_candidate_block,
    old_candidate_block,
    current_graph,
    data,
    kernel,
    n_threads,
    order=None,
):
    """Join the specified pivots, or all rows of a contiguous block."""
    heap_distances = current_graph[1]
    block_size = new_candidate_block.shape[0] if order is None else len(order)
    width = new_candidate_block.shape[1] + old_candidate_block.shape[1]
    rows_per_thread = (block_size // n_threads) + 1

    for t in numba.prange(n_threads):
        row = np.empty(width, dtype=np.int32)
        idx = 0
        max_updates = update_array.shape[1]
        for r in range(t * rows_per_thread, min((t + 1) * rows_per_thread, block_size)):
            if idx >= max_updates:
                break
            i = r if order is None else order[r]
            n_new, end = pack_candidates(new_candidate_block[i], old_candidate_block[i], row)
            for j in range(n_new):
                if idx >= max_updates:
                    break
                p = row[j]
                idx = _join_row(
                    update_array, t, idx, max_updates, p, data[p], heap_distances[p, 0],
                    row[:end], j + 1, heap_distances, data, kernel,
                )

        n_updates_per_thread[t] = idx


@numba.njit(fastmath=True, inline="always")
def four_distances(query, data, candidates, out, kernel):
    """Distances from ``query`` to the four rows ``data[candidates]`` (kernels 1, 2)."""
    if kernel == 1:
        d0, d1, d2, d3 = _four_sqeuclidean(
            query, data, candidates[0], candidates[1], candidates[2], candidates[3]
        )
    else:
        d0, d1, d2, d3 = _four_alt_dot(
            query, data, candidates[0], candidates[1], candidates[2], candidates[3]
        )
    out[0] = d0
    out[1] = d1
    out[2] = d2
    out[3] = d3


@numba.njit(fastmath=True, inline="always")
def four_distances_at(query, data, candidates, start, out, kernel):
    """Distances from ``query`` to ``data[candidates[start:start + 4]]`` (kernels 1, 2)."""
    if kernel == 1:
        d0, d1, d2, d3 = _four_sqeuclidean(
            query,
            data,
            candidates[start],
            candidates[start + 1],
            candidates[start + 2],
            candidates[start + 3],
        )
    else:
        d0, d1, d2, d3 = _four_alt_dot(
            query,
            data,
            candidates[start],
            candidates[start + 1],
            candidates[start + 2],
            candidates[start + 3],
        )
    out[0] = d0
    out[1] = d1
    out[2] = d2
    out[3] = d3
