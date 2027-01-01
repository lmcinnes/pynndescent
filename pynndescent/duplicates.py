"""Groups of identical rows, found by hashing.

Exact duplicates need care in two places: a pair of them defines no hyperplane
to split a search tree with (``hub_tree``), and the 8-bit codes of a progressive
build need not rank them ahead of other close neighbours (``progressive_build``).
"""
import numba
import numpy as np

_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)
_SEED = np.uint64(0xC2B2AE3D27D4EB4F)
_NEGATIVE_ZERO = np.uint32(0x80000000)


@numba.njit(inline="always")
def _mix(h, v):
    h = (h ^ v) * _MULTIPLIER
    return h ^ (h >> np.uint64(29))


@numba.njit(parallel=True, cache=True)
def _hash_float_rows(bits):
    out = np.empty(bits.shape[0], dtype=np.uint64)
    for i in numba.prange(bits.shape[0]):
        h = _SEED
        for j in range(bits.shape[1]):
            v = bits[i, j]
            h = _mix(h, np.uint64(0 if v == _NEGATIVE_ZERO else v))
        out[i] = h
    return out


@numba.njit(parallel=True, cache=True)
def _hash_byte_rows(data):
    out = np.empty(data.shape[0], dtype=np.uint64)
    for i in numba.prange(data.shape[0]):
        h = _SEED
        for j in range(data.shape[1]):
            h = _mix(h, np.uint64(data[i, j]))
        out[i] = h
    return out


@numba.njit(parallel=True, cache=True)
def _hash_csr_rows(indptr, indices, bits):
    out = np.empty(indptr.shape[0] - 1, dtype=np.uint64)
    for i in numba.prange(out.shape[0]):
        h = _SEED
        for j in range(indptr[i], indptr[i + 1]):
            v = bits[j]
            if v != 0 and v != _NEGATIVE_ZERO:  # skip explicit zeros
                h = _mix(_mix(h, np.uint64(indices[j])), np.uint64(v))
        out[i] = h
    return out


def duplicate_groups(data):
    """``(members, starts)`` of the groups of two or more identical rows.

    Group ``g`` is ``members[starts[g]:starts[g + 1]]``, in ascending order.
    ``data`` is a dense array, a CSR matrix with sorted indices or a (bit-packed)
    uint8 array. Rows are compared by a 64-bit hash of their float32 values, so
    a false match is possible in principle: use groups only where one is
    harmless.
    """
    if hasattr(data, "indptr"):
        values = np.ascontiguousarray(data.data, dtype=np.float32)
        hashes = _hash_csr_rows(data.indptr, data.indices, values.view(np.uint32))
    elif data.dtype == np.uint8:
        hashes = _hash_byte_rows(np.ascontiguousarray(data))
    else:
        values = np.ascontiguousarray(data, dtype=np.float32)
        hashes = _hash_float_rows(values.view(np.uint32))
    order = np.argsort(hashes, kind="stable")
    hashes = hashes[order]
    first = np.flatnonzero(np.r_[True, hashes[1:] != hashes[:-1]])
    sizes = np.diff(np.r_[first, order.shape[0]])
    members = order[np.repeat(sizes > 1, sizes)].astype(np.int32)
    starts = np.r_[0, np.cumsum(sizes[sizes > 1])].astype(np.int64)
    return members, starts


@numba.njit(cache=True)
def _demote(degrees, members, starts):
    out = degrees + np.int32(1)
    for g in range(starts.shape[0] - 1):
        best = members[starts[g]]
        for j in range(starts[g] + 1, starts[g + 1]):
            if degrees[members[j]] > degrees[best]:
                best = members[j]
        for j in range(starts[g], starts[g + 1]):
            if members[j] != best:
                out[members[j]] = 0
    return out


def distinct_hub_degrees(data, degrees):
    """``degrees`` for ranking hubs, with one candidate per group of identical rows.

    The other members rank below every other point. The order of the rest, and
    so the choice of hubs in data without duplicates, is unchanged.
    """
    members, starts = duplicate_groups(data)
    if members.shape[0] == 0:
        return degrees
    return _demote(degrees, members, starts)
