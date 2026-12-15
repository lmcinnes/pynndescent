"""The rp-tree leaf join must never drop updates for lack of buffer space.

Leaves are joined in blocks of ``n_threads * 64`` with per-thread buffers sized
for 64 full leaves; splitting a block across threads must therefore hand no
thread more than 64 leaves. With empty heaps every pair in a leaf passes the
distance threshold, so each thread's update count is exactly its pairs.
"""

import numpy as np
import pytest

from pynndescent.distances import squared_euclidean
from pynndescent.kernels import KERNEL_ALT_DOT, KERNEL_SQEUCLIDEAN
from pynndescent.progressive_build import (
    _join_leaves_alternative_dot,
    _join_leaves_sqeuclidean,
    encode_sq8_build,
)
from pynndescent.pynndescent_ import generate_leaf_updates
from pynndescent.search import default_prefetch_lines
from pynndescent.utils import make_heap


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
