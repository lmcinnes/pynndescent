"""Cosine joins for overlapping leader leaves.

Each point appears at most eight times. Compute every unordered pair once
per leaf, then let just one worker drain a point's rows into its heap in
the original order. Scratch space is bounded by one batch of leaves.
"""
import numba as nb
import numpy as np
from numba.extending import intrinsic
from llvmlite import ir

from pynndescent import kernels as fk
from pynndescent.distances import alternative_dot
from pynndescent.integer_dot import dot4_u8, dot4x4_u8, dot_u8
from pynndescent.utils import checked_flagged_heap_push, prefetch_row, prefetch_element


@nb.njit(parallel=True, fastmath=True, cache=True)
def _score_float(x, leaves, lengths, scores):
    for i in nb.prange(len(leaves)):
        row = leaves[i]
        m = lengths[i]
        for a in range(0, m, 4):
            b = a + 4
            while b + 4 <= m:
                dots = fk.dot4x4_float(x, row, a, b)
                for u in range(4):
                    for v in range(4):
                        d = fk.alt_dot_from_dot(dots[4 * u + v])
                        scores[i, a + u, b + v] = scores[i, b + v, a + u] = d
                b += 4
            # Upper triangle within the strip, then its partial right tile.
            for j in range(a, min(a + 4, m)):
                p = x[row[j]]
                for k in range(j + 1, min(a + 4, m)):
                    scores[i, j, k] = scores[i, k, j] = alternative_dot(p, x[row[k]])
                for k in range(b, m):
                    scores[i, j, k] = scores[i, k, j] = alternative_dot(p, x[row[k]])


@nb.njit(inline="always")
def _prefetch_point(codes, weights, meta, q, lines, with_weights):
    prefetch_row(codes, q, lines)
    prefetch_element(meta, q, 0)
    if with_weights:
        prefetch_row(weights[q], 0, lines)


@intrinsic
def _multiply_add(typingctx, x, y, z):
    def impl(context, builder, sig, args):
        return builder.fma(*args)

    return nb.float32(nb.float32, nb.float32, nb.float32), impl


@nb.njit(inline="always", fastmath=True)
def _sq8_distance(meta, p, s):
    off, sc = meta[p, 1], meta[p, 2]
    # The local scalar join folds 1 - (off + sc*s) into an FMA on M2.
    # Spell out the rounding point so vector code has the same heap ties.
    return fk.alt_dot_from_dot(_multiply_add(-sc, np.float32(s), np.float32(1) - off))


@nb.njit(parallel=True, fastmath=True, cache=True)
def _score_sq8(codes, weights, meta, lines, leaves, lengths, scores):
    """Score four rows at a time, converting their integer sums in row order."""
    for i in nb.prange(len(leaves)):
        row = leaves[i]
        m = lengths[i]
        for j in range(m):
            _prefetch_point(codes, weights, meta, row[j], lines, True)
        sums = np.empty((4, m), np.int32)
        for a in range(0, m, 4):
            b = a + 4
            while b + 4 <= m:
                s = dot4x4_u8(
                    codes,
                    row[b],
                    row[b + 1],
                    row[b + 2],
                    row[b + 3],
                    weights[row[a]],
                    weights[row[a + 1]],
                    weights[row[a + 2]],
                    weights[row[a + 3]],
                )
                sums[0, b + 0] = s[0]
                sums[0, b + 1] = s[1]
                sums[0, b + 2] = s[2]
                sums[0, b + 3] = s[3]
                sums[1, b + 0] = s[4]
                sums[1, b + 1] = s[5]
                sums[1, b + 2] = s[6]
                sums[1, b + 3] = s[7]
                sums[2, b + 0] = s[8]
                sums[2, b + 1] = s[9]
                sums[2, b + 2] = s[10]
                sums[2, b + 3] = s[11]
                sums[3, b + 0] = s[12]
                sums[3, b + 1] = s[13]
                sums[3, b + 2] = s[14]
                sums[3, b + 3] = s[15]
                b += 4
            for j in range(a, min(m, a + 4)):
                p = row[j]
                for k in range(j + 1, min(a + 4, m)):
                    sums[j - a, k] = dot_u8(codes, row[k], weights[p])
                for k in range(b, m):
                    sums[j - a, k] = dot_u8(codes, row[k], weights[p])
                for k in range(j + 1, m):
                    d = _sq8_distance(meta, p, sums[j - a, k])
                    scores[i, j, k] = scores[i, k, j] = d


@nb.njit(cache=True)
def _link(leaves, base, heads, nxt, lengths):
    # Reverse scan. An absolute slot outside the block terminates a list.
    width = leaves.shape[1]
    for i in range(len(leaves) - 1, -1, -1):
        m = 0
        for j in range(width):
            p = leaves[i, j]
            if p < 0:
                break
            nxt[i, j] = heads[p]
            heads[p] = base + i * width + j
            m += 1
        lengths[i] = m


@nb.njit(parallel=True, cache=True)
def _consume(heap, leaves, base, heads, nxt, lengths, scores):
    idx, ds, flags = heap
    width = leaves.shape[1]
    for i in nb.prange(len(leaves)):
        for j in range(lengths[i]):
            p = leaves[i, j]
            pos = heads[p] - base
            if pos != i * width + j:
                continue
            while pos >= 0:
                a, b = pos // width, pos % width
                for c in range(lengths[a]):
                    if c == b:
                        continue
                    d = scores[a, b, c]
                    if d < ds[p, 0]:
                        checked_flagged_heap_push(
                            ds[p], idx[p], flags[p], d, leaves[a, c], np.uint8(1)
                        )
                pos = nxt[a, b] - base


def join_leaves(heap, leaves, n_threads, *, data=None, sq8=None):
    """Score dense leaves and apply linked occurrences with one writer per heap.

    A point's partners in each upper-triangular join occur in column order
    (apart from the diagonal). Symmetric storage preserves that order also
    for SQ8, where swapping query and code would change the score.
    """
    batch = min(len(leaves), n_threads * 16)
    if not batch:
        return
    width = leaves.shape[1]
    heads = np.full(len(heap[0]), -1, np.int64)
    nxt = np.empty((batch, width), np.int64)
    lengths = np.empty(batch, np.int32)
    scores = np.empty((batch, width, width), np.float32)
    for a in range(0, len(leaves), batch):
        rows = leaves[a : a + batch]
        _link(rows, a * width, heads, nxt, lengths)
        if sq8 is None:
            _score_float(data, rows, lengths, scores)
        else:
            _score_sq8(*sq8, rows, lengths, scores)
        _consume(heap, rows, a * width, heads, nxt, lengths, scores)


# One bit per packed candidate. Eight leaf identifiers per point let each
# thread transpose just the active row into its private scratch table.
ONE = np.uint64(1)
ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
N_BINS = 1 << 16
FILTER_ROUNDS = 3


@nb.njit(cache=True)
def leaf_memberships(leaves, n):
    """Hash leaf IDs to 16 bits. Collisions can skip a novel pair in early rounds."""
    width = 8
    bins = N_BINS
    ids = np.empty((n, width), np.uint16)
    used = np.zeros(n, np.uint8)
    for l, leaf in enumerate(leaves):
        slot = l & (bins - 1)
        for p in leaf:
            if p < 0:
                break
            assert used[p] < width
            ids[p, used[p]] = slot
            used[p] += 1
    for p in range(n):
        assert used[p] > 0
        for j in range(used[p], width):
            ids[p, j] = ids[p, 0]
    return ids


@intrinsic
def _popcount(typingctx, word):
    def impl(context, builder, sig, args):
        return builder.ctpop(args[0])

    return nb.types.int64(nb.types.uint64), impl


@intrinsic
def _first(typingctx, word):
    """Bit index of lowest set bit, 64 on empty."""

    def impl(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return nb.types.int64(nb.types.uint64), impl


@nb.njit(inline="always")
def _suffix(size, a):
    # Avoid ever shifting by 64, including the last position in a full row.
    return (ALL >> np.uint64(64 - size)) & ~(
        ((ONE << np.uint64(a)) - ONE) * np.uint64(2) + ONE
    )


@nb.njit(inline="always")
def _clear_low(word):
    return word & (word - ONE)


@nb.njit(inline="always")
def _take_four(row, available):
    j = _first(available)
    available = _clear_low(available)
    k = _first(available)
    available = _clear_low(available)
    l = _first(available)
    available = _clear_low(available)
    m = _first(available)
    return row[j], row[k], row[l], row[m], _clear_low(available)


@nb.njit(inline="always", fastmath=True)
def _score_four(sq, u, t, idx, p, q0, q1, q2, q3, heap_d, data, weights, meta):
    if sq:
        s0, s1, s2, s3 = dot4_u8(data, q0, q1, q2, q3, weights[p])
        off, sc = meta[p, 1], meta[p, 2]
        d0 = fk.alt_dot_from_dot(np.float32(1) - (off + sc * np.float32(s0)))
        d1 = fk.alt_dot_from_dot(np.float32(1) - (off + sc * np.float32(s1)))
        d2 = fk.alt_dot_from_dot(np.float32(1) - (off + sc * np.float32(s2)))
        d3 = fk.alt_dot_from_dot(np.float32(1) - (off + sc * np.float32(s3)))
    else:
        d0, d1, d2, d3 = fk._four_alt_dot(data[p], data, q0, q1, q2, q3)
    thresh = heap_d[p, 0]
    idx = fk._emit(u, t, idx, p, q0, d0, thresh, heap_d)
    idx = fk._emit(u, t, idx, p, q1, d1, thresh, heap_d)
    idx = fk._emit(u, t, idx, p, q2, d2, thresh, heap_d)
    return fk._emit(u, t, idx, p, q3, d3, thresh, heap_d)


@nb.njit(inline="always", fastmath=True)
def _score_one(sq, u, t, idx, p, q, heap_d, data, weights, meta):
    if sq:
        s = dot_u8(data, q, weights[p])
        d = fk.alt_dot_from_dot(
            np.float32(1) - (meta[p, 1] + meta[p, 2] * np.float32(s))
        )
    else:
        d = fk.alternative_dot(data[p], data[q])
    return fk._emit(u, t, idx, p, q, d, heap_d[p, 0], heap_d)


def _make_join(sq):
    # Bind precision at compile time so each specialization only emits
    # kernels for its data type. Callers provide space for all possible pairs.
    @nb.njit(cache=True, parallel=True, fastmath=True)
    def join(
        updates,
        counts,
        new,
        old,
        heap_d,
        data,
        weights,
        meta,
        lines,
        order,
        ids,
        scratch,
    ):
        nt = len(counts)
        steps = len(order) // nt + 1
        for t in nb.prange(nt):
            row = np.empty(64, np.int32)
            skip = np.empty(64, np.uint64)
            seen = scratch[t]
            idx = 0
            for r in range(t * steps, min(len(order), (t + 1) * steps)):
                i = order[r]
                front, size = fk.pack_candidates(new[i], old[i], row)
                if sq:
                    for j in range(size):
                        _prefetch_point(data, weights, meta, row[j], lines, j < front)
                # Walk backwards. The union of each point's leaf masks is
                # exactly the set of later positions with a shared bin.
                for j in range(size - 1, -1, -1):
                    bit = ONE << np.uint64(j)
                    matches = np.uint64(0)
                    for leaf in ids[row[j]]:
                        matches |= seen[leaf]
                        seen[leaf] |= bit
                    skip[j] = matches
                for j in range(front):
                    p = row[j]
                    avail = _suffix(size, j) & ~skip[j]
                    for _ in range(_popcount(avail) // 4):
                        q0, q1, q2, q3, avail = _take_four(row, avail)
                        idx = _score_four(
                            sq,
                            updates,
                            t,
                            idx,
                            p,
                            q0,
                            q1,
                            q2,
                            q3,
                            heap_d,
                            data,
                            weights,
                            meta,
                        )
                    while avail:
                        q = row[_first(avail)]
                        avail = _clear_low(avail)
                        idx = _score_one(
                            sq, updates, t, idx, p, q, heap_d, data, weights, meta
                        )
                for j in range(size):
                    for leaf in ids[row[j]]:
                        seen[leaf] = 0
            counts[t] = idx

    return join


join_float = _make_join(False)
join_sq8 = _make_join(True)
