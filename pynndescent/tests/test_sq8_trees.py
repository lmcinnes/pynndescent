"""Initialisation forests whose split sides are decided on SQ8 codes."""

import numba
import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from pynndescent import NNDescent
from pynndescent.hybrid_forest import _dense_plane, make_hybrid_leaf_array
from pynndescent.integer_dot import dot_u8
from pynndescent.sq8_trees import _code_side, _quantize_plane, encode_tree_codes


def _clustered(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((20, dim)).astype(np.float32) * 3
    labels = rng.integers(0, 20, n)
    return (centres[labels] + rng.standard_normal((n, dim))).astype(np.float32)


@numba.njit
def _float_and_code_margins(data, codes, lo, scales, p, q, angular):
    dim = data.shape[1]
    plane = np.empty(dim, np.float32)
    offset = _dense_plane(data, p, q, plane, angular)
    weights = np.zeros((1, codes.shape[1]), np.int8)
    threshold = _quantize_plane(plane, offset, lo, scales, weights)
    n = data.shape[0]
    margins = np.empty(n, np.float64)
    sides = np.empty(n, np.uint8)
    for i in range(n):
        m = np.float64(offset)
        for d in range(dim):
            m += plane[d] * data[i, d]
        margins[i] = m
        sides[i] = _code_side(dot_u8(codes, i, weights), threshold, np.uint64(1), i)
    return margins, sides


@pytest.mark.parametrize("angular", [False, True])
def test_code_sides_match_float_sides_away_from_the_plane(angular):
    data = _clustered(3000, 200)
    if angular:
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    codes, lo, scales, _ = encode_tree_codes(data)
    margins, sides = _float_and_code_margins(data, codes, lo, scales, 3, 1700, angular)
    float_sides = (margins < 0).astype(np.uint8)
    # Quantization error is a small fraction of the margin spread
    far = np.abs(margins) > 0.05 * np.abs(margins).max()
    assert far.mean() > 0.5
    assert np.mean(sides[far] == float_sides[far]) > 0.999
    assert np.mean(sides == float_sides) > 0.97


def _check_partition(leaves, n, n_trees, leaf_size):
    counts = np.bincount(leaves[leaves >= 0], minlength=n)
    assert np.all(counts == n_trees)
    sizes = (leaves >= 0).sum(axis=1)
    assert sizes.max() <= leaf_size and sizes.min() > 0


@pytest.mark.parametrize("angular", [False, True])
def test_code_forest_is_a_partition(angular):
    data = _clustered(20000, 160)
    codes = encode_tree_codes(data)
    leaves = make_hybrid_leaf_array(data, 4, 50, 7, angular=angular, codes=codes)
    _check_partition(leaves, data.shape[0], 4, 50)
    # A small local budget sends nodes through the breadth-first level passes
    leaves = make_hybrid_leaf_array(
        data, 4, 50, 7, angular=angular, codes=codes, local_bytes=4096
    )
    _check_partition(leaves, data.shape[0], 4, 50)


def test_code_forest_is_thread_count_independent():
    data = _clustered(20000, 160)
    codes = encode_tree_codes(data)
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = make_hybrid_leaf_array(data, 3, 40, 11, codes=codes, local_bytes=8192)
        numba.set_num_threads(original)
        many = make_hybrid_leaf_array(data, 3, 40, 11, codes=codes, local_bytes=8192)
    finally:
        numba.set_num_threads(original)
    np.testing.assert_array_equal(one, many)


def test_tree_codes_graph_recall():
    data = _clustered(4000, 256)
    k = 10
    true_ind = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(data)[1][:, 1:]

    def recall(index):
        graph = index._neighbor_graph[0]
        return np.mean([np.intersect1d(a, b).size / k for a, b in zip(graph, true_ind)])

    coded = NNDescent(data, n_neighbors=k, random_state=0, tree_codes=True)
    assert not hasattr(coded, "_tree_codes")
    plain = NNDescent(data, n_neighbors=k, random_state=0, tree_codes=False)
    assert recall(coded) >= recall(plain) - 0.01


def test_tree_codes_selection(monkeypatch):
    import pynndescent.pynndescent_ as pynnd

    calls = []
    original = pynnd.sq8_build_codes

    def recording(data):
        calls.append(data.shape)
        return original(data)

    monkeypatch.setattr(pynnd, "sq8_build_codes", recording)
    # "auto" follows the progressive build (from 512 features up)
    NNDescent(_clustered(1500, 160), n_neighbors=5, random_state=0)
    assert calls == []
    NNDescent(_clustered(1500, 576), n_neighbors=5, random_state=0)
    assert calls == [(1500, 576)]
    NNDescent(_clustered(1500, 160), n_neighbors=5, random_state=0, progressive_build=True)
    assert calls == [(1500, 576), (1500, 160)]
    del calls[:]
    # Explicit SQ8 can opt in below 512 features without changing auto.
    short = _clustered(1500, 200)
    NNDescent(short, n_neighbors=5, random_state=0)
    assert calls == []
    explicit = NNDescent(short, n_neighbors=5, random_state=0, progressive_build="sq8")
    forced = NNDescent(short, n_neighbors=5, random_state=0, progressive_build=True)
    assert calls == [short.shape, short.shape]
    for a, b in zip(explicit.neighbor_graph, forced.neighbor_graph):
        np.testing.assert_array_equal(a, b)
    del calls[:]
    NNDescent(_clustered(1500, 576), n_neighbors=5, random_state=0, tree_codes=False)
    NNDescent(_clustered(1500, 576), n_neighbors=5, random_state=0, progressive_build=False)
    NNDescent(_clustered(1500, 576), n_neighbors=5, random_state=0, metric="manhattan")
    assert calls == []
    NNDescent(_clustered(1500, 64), n_neighbors=5, random_state=0, tree_codes=True)
    assert calls == [(1500, 64)]


def test_tree_codes_validation():
    with pytest.raises(ValueError, match="tree_codes"):
        NNDescent(_clustered(200, 300), n_neighbors=5, tree_codes="yes")

