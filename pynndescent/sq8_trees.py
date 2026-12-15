"""Random projection splits evaluated on 8-bit scalar quantized (SQ8) codes.

The initialisation forest only needs leaves of mutually nearby points, so the
side of each split may be decided approximately. Splits are still *chosen* in
float space (the hyperplane between two random points of the node), then moved
into code space: with ``x_j ~ lo_j + scale_j * c_j`` the margin is

    <h, x> + b  ~  <h * scale, c> + (<h, lo> + b).

``u = h * scale`` is rounded to int8 weights ``w = round(u / step)`` with
``step = max|u| / 127`` and the margin becomes ``<w, c> - threshold`` with
``threshold = -(<h, lo> + b) / step``. Sides are computed with the same u8 x s8
integer dot products as quantized search, reading a quarter of the bytes of
float rows; points exactly on the (quantized) plane get a hashed random side.
"""

import numba
import numpy as np

from pynndescent.hybrid_forest import (
    _U,
    _dense_plane,
    _mix64,
    _two_points,
)
from pynndescent.integer_dot import dot_u8
from pynndescent.progressive_build import sq8_build_codes

def encode_tree_codes(data):
    """(codes, lo, scales, hi): SQ8 codes of ``data`` with rows padded to cache
    lines, as the progressive build encodes them (so one encoding serves both)."""
    return sq8_build_codes(data)


@numba.njit(fastmath=True, inline="always", cache=True)
def _quantize_plane(plane, offset, lo, scales, weights):
    """Write int8 weights for ``plane`` into ``weights[0]``; return the threshold."""
    dim = plane.shape[0]
    u_max = np.float32(0.0)
    const = np.float64(offset)
    for d in range(dim):
        u = plane[d] * scales[d]
        if abs(u) > u_max:
            u_max = abs(u)
        const += np.float64(plane[d]) * np.float64(lo[d])
    if u_max == 0.0:
        for d in range(weights.shape[1]):
            weights[0, d] = 0
        return np.float64(0.0)
    inv_step = np.float32(127.0) / u_max
    for d in range(dim):
        weights[0, d] = np.int8(np.rint(plane[d] * scales[d] * inv_step))
    for d in range(dim, weights.shape[1]):
        weights[0, d] = 0
    return -const * np.float64(inv_step)


@numba.njit(inline="always", cache=True)
def _code_side(dot, threshold, seed, point):
    diff = np.float64(dot) - threshold
    if diff == 0.0:
        return np.uint8(_mix64(seed ^ _U(point)) & _U(1))
    if diff > 0.0:
        return np.uint8(0)
    return np.uint8(1)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _code_planes(
    data, perm, s_tree, s_start, s_end, s_seed, lo, scales, weights, thresholds, angular
):
    dim = data.shape[1]
    for s in numba.prange(s_tree.shape[0]):
        t = s_tree[s]
        plane = np.empty(dim, np.float32)
        a, b = _two_points(s_seed[s], s_end[s] - s_start[s])
        offset = _dense_plane(
            data, perm[t, s_start[s] + a], perm[t, s_start[s] + b], plane, angular
        )
        thresholds[s] = _quantize_plane(plane, offset, lo, scales, weights[s])


@numba.njit(parallel=True, boundscheck=False, cache=True)
def _code_sides(codes, assign, weights, thresholds, s_seed, sides):
    n = codes.shape[0]
    n_trees = assign.shape[0]
    chunk = 1024
    n_chunks = (n + chunk - 1) // chunk
    for c in numba.prange(n_chunks):
        for p in range(c * chunk, min(n, (c + 1) * chunk)):
            for t in range(n_trees):
                s = assign[t, p]
                if s >= 0:
                    sides[p, t] = _code_side(
                        dot_u8(codes, p, weights[s]), thresholds[s], s_seed[s], p
                    )


@numba.njit(parallel=True, fastmath=True, boundscheck=False, cache=True)
def _code_local_subtrees(
    data, codes, lo, scales, perm, leaf_mark, d_tree, d_start, d_end, d_seed, d_depth,
    leaf_size, max_depth, angular,
):
    dim = data.shape[1]
    width = codes.shape[1]
    for s in numba.prange(d_tree.shape[0]):
        t = d_tree[s]
        plane = np.empty(dim, np.float32)
        weights = np.zeros((1, width), np.int8)
        st_start = np.empty(256, np.int64)
        st_end = np.empty(256, np.int64)
        st_seed = np.empty(256, np.uint64)
        st_depth = np.empty(256, np.int64)
        st_start[0] = d_start[s]
        st_end[0] = d_end[s]
        st_seed[0] = d_seed[s]
        st_depth[0] = d_depth[s]
        top = 1
        while top > 0:
            top -= 1
            a0 = st_start[top]
            a1 = st_end[top]
            seed = st_seed[top]
            depth = st_depth[top]
            size = a1 - a0
            if size <= leaf_size or depth >= max_depth or top >= 254:
                leaf_mark[t, a0] = 1
                continue
            a, b = _two_points(seed, size)
            offset = _dense_plane(data, perm[t, a0 + a], perm[t, a0 + b], plane, angular)
            threshold = _quantize_plane(plane, offset, lo, scales, weights)
            lo_i = a0
            hi_i = a1
            while lo_i < hi_i:
                point = perm[t, lo_i]
                if _code_side(dot_u8(codes, point, weights), threshold, seed, point) == 0:
                    lo_i += 1
                else:
                    hi_i -= 1
                    perm[t, lo_i] = perm[t, hi_i]
                    perm[t, hi_i] = point
            left = lo_i - a0
            if left == 0 or left == size:
                left = size // 2
            st_start[top] = a0 + left
            st_end[top] = a1
            st_seed[top] = _mix64(seed * _U(2) + _U(1))
            st_depth[top] = depth + 1
            top += 1
            st_start[top] = a0
            st_end[top] = a0 + left
            st_seed[top] = _mix64(seed * _U(2))
            st_depth[top] = depth + 1
            top += 1
