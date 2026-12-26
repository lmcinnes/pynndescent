"""Check direct RP heap writes, buffered joins, SQ8 tiles and exact rescoring.

Leaves are joined in blocks of ``n_threads * 64`` with per-thread buffers sized
for 64 full leaves; splitting a block across threads must therefore hand no
thread more than 64 leaves. With empty heaps every pair in a leaf passes the
distance threshold, so each thread's update count is exactly its pairs.
"""

import numpy as np
import pytest

from pynndescent.distances import alternative_dot, squared_euclidean
from pynndescent.kernels import KERNEL_ALT_DOT, KERNEL_SQEUCLIDEAN
from pynndescent.progressive_build import (
    _join_candidates_alternative_dot,
    _join_candidates_sqeuclidean,
    _join_row,
    _rescore_alternative_dot,
    _rescore_sqeuclidean,
    _join_leaves_alternative_dot,
    _join_leaves_direct_alternative_dot,
    _join_leaves_direct_sqeuclidean,
    _join_leaves_sqeuclidean,
    encode_sq8_build,
)
from pynndescent.pynndescent_ import generate_leaf_updates, init_rp_tree
from pynndescent.search import default_prefetch_lines
from pynndescent.utils import (
    apply_sorted_graph_update_array,
    leaf_tree_ranges,
    make_heap,
    sort_updates_by_block,
)


def _full_block(n_threads, leaf_size, rng):
    n_leaves = n_threads * 64
    n = n_leaves * leaf_size
    data = rng.standard_normal((n, 16)).astype(np.float32)
    leaves = rng.permutation(n).astype(np.int32).reshape(n_leaves, leaf_size)
    per_thread = int(n_leaves * leaf_size * (leaf_size - 1) / (2 * n_threads)) + 1
    return data, leaves, per_thread


@pytest.mark.parametrize("n_threads", [2, 4, 7])
def test_dense_leaf_join_keeps_every_pair(n_threads):
    rng = np.random.default_rng(0)
    leaf_size = 12
    data, leaves, per_thread = _full_block(n_threads, leaf_size, rng)
    heap = make_heap(data.shape[0], 10)
    updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
    counts = np.zeros(n_threads, dtype=np.int32)
    generate_leaf_updates(
        updates, counts, leaves, heap, data, squared_euclidean, n_threads
    )
    assert counts.sum() == leaves.shape[0] * leaf_size * (leaf_size - 1) // 2


@pytest.mark.parametrize("n_threads", [2, 4, 7])
@pytest.mark.parametrize("kernel", [KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT])
def test_progressive_leaf_join_keeps_every_pair(n_threads, kernel):
    rng = np.random.default_rng(1)
    leaf_size = 12
    data, leaves, per_thread = _full_block(n_threads, leaf_size, rng)
    if kernel == KERNEL_ALT_DOT:
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    codes, weights, meta = encode_sq8_build(data, kernel)
    lines = default_prefetch_lines(codes)
    heap = make_heap(data.shape[0], 10)
    updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
    counts = np.zeros(n_threads, dtype=np.int32)
    join = (
        _join_leaves_sqeuclidean
        if kernel == KERNEL_SQEUCLIDEAN
        else _join_leaves_alternative_dot
    )
    join(updates, counts, leaves, heap[1], codes, weights, meta, lines, n_threads)
    assert counts.sum() == leaves.shape[0] * leaf_size * (leaf_size - 1) // 2


def _leaves(n, n_trees, max_leaf, rng):
    """Leaf rows of n_trees random partitions, with short leaves padded by -1."""
    rows = []
    for _ in range(n_trees):
        perm = rng.permutation(n)
        start = 0
        while start < n:
            size = int(rng.integers(1, max_leaf + 1))
            leaf = perm[start : start + size]
            rows.append(np.concatenate([leaf, np.full(max_leaf - len(leaf), -1)]))
            start += size
    return np.array(rows, dtype=np.int32)


def test_leaf_tree_ranges_finds_whole_trees():
    leaves = np.array([[2, 0, -1], [1, -1, 0], [1, 0, -1], [2, -1, -1]], dtype=np.int32)
    # entries after the first -1 are ignored, as in the leaf joins
    assert leaf_tree_ranges(leaves, 3).tolist() == [[0, 2], [2, 4]]
    rng = np.random.default_rng(3)
    ranges = leaf_tree_ranges(_leaves(100, 4, 9, rng), 100)
    assert ranges.shape == (4, 2)


@pytest.mark.parametrize(
    "leaves, n",
    [
        ([[0, 1], [1, 2]], 3),  # overlap within a tree
        ([[0, 0, 1]], 2),  # duplicate within a leaf
        ([[0, 1, 2], [0, -1, -1]], 3),  # trailing partial tree
        ([[-1]], 3),  # no leaves
    ],
)
def test_leaf_tree_ranges_rejects_non_partitions(leaves, n):
    assert leaf_tree_ranges(np.array(leaves, dtype=np.int32), n).shape == (0, 2)


@pytest.mark.parametrize("leaves", [[[0, 1, 3]], [[0, 0], [2, 3]]])
def test_leaf_tree_ranges_out_of_bounds(leaves):
    with pytest.raises(ValueError, match="out-of-range"):
        leaf_tree_ranges(np.array(leaves, dtype=np.int32), 3)


def _bucketed(join, heap, leaves, n_threads):
    """Reference: the leaf join through per-thread updates, sort and apply."""
    max_leaf = leaves.shape[1]
    block = n_threads * 64
    per_thread = int(block * max_leaf * (max_leaf - 1) / (2 * n_threads)) + 1
    updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
    sorted_updates = np.empty((n_threads, 2 * per_thread, 3), dtype=np.float32)
    counts = np.zeros(n_threads, dtype=np.int32)
    offsets = np.zeros((n_threads, n_threads + 1), dtype=np.int64)
    n = heap[0].shape[0]
    for b in range(leaves.shape[0] // block + 1):
        join(updates, counts, leaves[b * block : (b + 1) * block])
        sort_updates_by_block(updates, counts, sorted_updates, offsets, n, n_threads)
        apply_sorted_graph_update_array(heap, sorted_updates, offsets, n_threads)


def _assert_same_heaps(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("n_threads", [1, 3])
def test_direct_leaf_init_matches_bucketed(n_threads):
    rng = np.random.default_rng(4)
    n = 1500
    # small integer coordinates give many distance ties, so push order matters
    data = rng.integers(0, 3, size=(n, 6)).astype(np.float32)
    leaves = _leaves(n, 5, 24, rng)
    direct = make_heap(n, 8)
    init_rp_tree(data, squared_euclidean, direct, leaves, n_threads)
    bucketed = make_heap(n, 8)
    _bucketed(
        lambda u, c, block: generate_leaf_updates(
            u, c, block, bucketed, data, squared_euclidean, n_threads
        ),
        bucketed, leaves, n_threads,
    )
    _assert_same_heaps(direct, bucketed)


@pytest.mark.parametrize("n_threads", [1, 3])
@pytest.mark.parametrize("kernel", [KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT])
def test_direct_progressive_leaf_join_matches_bucketed(n_threads, kernel):
    rng = np.random.default_rng(5)
    n = 1500
    data = rng.integers(0, 3, size=(n, 70)).astype(np.float32)
    if kernel == KERNEL_ALT_DOT:
        data += 0.5
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    leaves = _leaves(n, 5, 24, rng)
    codes, weights, meta = encode_sq8_build(data, kernel)
    lines = default_prefetch_lines(codes)
    if kernel == KERNEL_SQEUCLIDEAN:
        direct_join, join = _join_leaves_direct_sqeuclidean, _join_leaves_sqeuclidean
    else:
        direct_join, join = _join_leaves_direct_alternative_dot, _join_leaves_alternative_dot
    direct = make_heap(n, 8)
    direct_join(leaf_tree_ranges(leaves, n), leaves, direct[0], direct[1], direct[2],
                codes, weights, meta, lines)
    bucketed = make_heap(n, 8)
    _bucketed(
        lambda u, c, block: join(u, c, block, bucketed[1], codes, weights, meta, lines,
                                 n_threads),
        bucketed, leaves, n_threads,
    )
    _assert_same_heaps(direct, bucketed)


def _candidate_blocks(n, rows, width, rng):
    new = np.full((rows, width), -1, dtype=np.int32)
    old = np.full((rows, width), -1, dtype=np.int32)
    for i in range(rows):
        size = int(rng.integers(0, width + 1))
        new[i, rng.choice(width, size, replace=False)] = rng.choice(n, size, replace=False)
        size = int(rng.integers(0, width + 1))
        old[i, rng.choice(width, size, replace=False)] = rng.choice(n, size, replace=False)
        if size and (new[i] >= 0).any():
            # a point can be both a new and an old candidate of a vertex
            old[i, rng.choice(np.flatnonzero(old[i] >= 0))] = rng.choice(new[i][new[i] >= 0])
    return new, old


@pytest.mark.parametrize("kernel", [KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT])
@pytest.mark.parametrize("capacity", [None, 50])
def test_tiled_candidate_join_matches_untiled(kernel, capacity):
    rng = np.random.default_rng(6)
    n, n_threads = 2000, 3
    data = rng.standard_normal((n, 130)).astype(np.float32)
    if kernel == KERNEL_ALT_DOT:
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    codes, weights, meta = encode_sq8_build(data, kernel)
    lines = default_prefetch_lines(codes)
    new, old = _candidate_blocks(n, 400, 12, rng)
    # heap roots between the 20th and 60th percentiles of pair distances, so
    # that a share of pairs is rejected on either side
    dist = squared_euclidean if kernel == KERNEL_SQEUCLIDEAN else alternative_dot
    pairs = rng.integers(0, n, (2000, 2))
    sample = np.array([dist(data[a], data[b]) for a, b in pairs])
    heap_d = np.quantile(sample, rng.uniform(0.2, 0.6, (n, 1))).astype(np.float32)
    order = rng.permutation(len(new)).astype(np.int32)[::2].copy()
    per_thread = capacity or len(order) * 12 * 18
    updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
    counts = np.zeros(n_threads, dtype=np.int32)
    join = (_join_candidates_sqeuclidean if kernel == KERNEL_SQEUCLIDEAN
            else _join_candidates_alternative_dot)
    join(updates, counts, new, old, heap_d, codes, weights, meta, lines, n_threads, order)

    # Replay the scalar/1x4 path on the same pivots, packing independently.
    reference = np.zeros_like(updates)
    block = len(order) // n_threads + 1
    for t in range(n_threads):
        count = 0
        for i in order[t * block : (t + 1) * block]:
            front = new[i, new[i] >= 0]
            row = np.concatenate((front, old[i, old[i] >= 0]))
            for j, p in enumerate(front):
                count = _join_row(reference, t, count, per_thread, p, heap_d[p, 0],
                                  row, j + 1, heap_d, codes, weights, meta, kernel)
        assert counts[t] == count > 0
        if capacity:
            assert count == capacity
        np.testing.assert_array_equal(
            updates[t, :count].view(np.uint32), reference[t, :count].view(np.uint32)
        )


@pytest.mark.parametrize("kernel", [KERNEL_SQEUCLIDEAN, KERNEL_ALT_DOT])
def test_batched_rescore_preserves_heap_and_flags(kernel):
    rng = np.random.default_rng(7)
    n, width, keep = 43, 11, 8
    x = rng.uniform(0, 1, (n, 67)).astype(np.float32)
    if kernel == KERNEL_ALT_DOT:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = np.array([rng.choice(n, width, replace=False) for _ in x], dtype=np.int32)
    ids[::2, 2] = -1
    ids[1::2, -1] = -1
    flags = rng.integers(0, 3, ids.shape, dtype=np.uint8)
    order = rng.permutation(n)
    out_i, out_d, out_f = make_heap(n, keep)
    rescore = (_rescore_sqeuclidean if kernel == KERNEL_SQEUCLIDEAN
               else _rescore_alternative_dot)
    rescore(ids, flags, x, keep, order, out_i, out_d, out_f, 3, default_prefetch_lines(x))
    dist = squared_euclidean if kernel == KERNEL_SQEUCLIDEAN else alternative_dot
    for i, row in enumerate(ids):
        distances = np.array([dist(x[i], x[q]) if q >= 0 else np.inf for q in row])
        expected = np.argsort(distances)[:keep][::-1]
        np.testing.assert_array_equal(out_i[i], row[expected])
        np.testing.assert_array_equal(out_f[i], flags[i, expected])
        np.testing.assert_allclose(out_d[i], distances[expected], atol=1e-6, rtol=1e-5)
