"""Reference checks for SQ code transforms, traversal and membership selection."""

import pickle

import numpy as np
import pytest

from pynndescent import NNDescent
from pynndescent.quantized_search import (
    _partition_scores,
    encode,
    encode_rotated_sq4,
    fit_scalar_quantizer,
)
from pynndescent.search import _tree_leaf, stack_search_forest
from pynndescent.sq_encoding import (
    adjust_sq4,
    query_moments,
    rotate_query,
    rotate_rows,
    rotation_weights,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(19)
    x = rng.standard_normal((1200, 37), dtype=np.float32)
    return x, rng.standard_normal((8, 37), dtype=np.float32)


def make_index(x, metric="euclidean", quantization="sq4_rotated", precision="float16", **kw):
    return NNDescent(
        x, metric=metric, n_neighbors=12, quantization=quantization, n_jobs=1,
        rerank_precision=precision, random_state=42, **kw,
    )


@pytest.mark.parametrize("d", [1, 5, 37, 128, 200, 768, 2048])
def test_rotation_is_orthogonal(d):
    weights = rotation_weights(d, 17)
    np.testing.assert_array_equal(weights, rotation_weights(d, 17))
    x = np.random.default_rng(12).standard_normal((4, d), dtype=np.float32)
    y = rotate_rows(x, weights)
    np.testing.assert_allclose(y @ y.T, x @ x.T, rtol=3e-5, atol=2e-4)
    np.testing.assert_array_equal(y[0], rotate_query(x[0], weights))


@pytest.mark.parametrize("clip", [0.003, None])
def test_rotated_streaming_encoder(data, clip):
    x, _ = data
    weights = rotation_weights(x.shape[1], 42)
    y = rotate_rows(x, weights)
    offset, scale = fit_scalar_quantizer(y, 4, clip_quantile=clip)
    codes = encode(y, offset, scale, 4)
    dest = np.full((len(x), 64), 255, np.uint8)
    a, b, result = encode_rotated_sq4(x, weights, clip, out=dest)
    np.testing.assert_array_equal(a, offset)
    np.testing.assert_array_equal(b, scale)
    np.testing.assert_array_equal(result[:, :codes.shape[1]], codes)
    assert not dest[:, codes.shape[1]:].any()


@pytest.mark.parametrize("metric", ["dot", "euclidean"])
def test_rotation_only_affects_codes(data, metric):
    x, q = data
    plain = make_index(x, metric, "sq4", "float32")
    rotated = make_index(x, metric, "sq4_rotated", "float32")
    plain.prepare()
    rotated.prepare()
    assert rotated._sq_codes.shape == plain._sq_codes.shape
    assert not np.array_equal(rotated._sq_codes, plain._sq_codes)
    np.testing.assert_array_equal(rotated._vertex_order, plain._vertex_order)
    np.testing.assert_array_equal(rotated._search_graph.indices, plain._search_graph.indices)
    for field in ["hyperplanes", "indices", "children", "offsets"]:
        np.testing.assert_array_equal(
            getattr(rotated._search_forest[0], field), getattr(plain._search_forest[0], field)
        )
    kw = dict(k=10, candidate_width=48, expansion_budget=35)
    ids, d = rotated.query(q, **kw)
    if metric == "euclidean":
        expected = np.linalg.norm(q[:, None] - x[ids], axis=-1)
    else:
        xn = x / np.linalg.norm(x, axis=1, keepdims=True)
        qn = q / np.linalg.norm(q, axis=1, keepdims=True)
        expected = 1 - np.einsum("ijd,id->ij", xn[ids], qn)
    np.testing.assert_allclose(d, expected, atol=2e-5)
    loaded = pickle.loads(pickle.dumps(rotated))
    np.testing.assert_array_equal(loaded.query_indices(q, **kw), ids)
    assert (loaded.query_indices(x[:50], k=1, candidate_width=40)[:, 0] == np.arange(50)).mean() > .95


def test_partial_selection_ties():
    rng = np.random.default_rng(4)
    for size in [1, 2, 7, 32, 45, 300]:
        scores = rng.integers(-2, 3, size).astype("f")
        ids = rng.permutation(size).astype("i")
        expected = ids[np.lexsort((ids, scores))]
        for k in range(size):
            s, i = scores.copy(), ids.copy()
            _partition_scores(s, i, size, k)
            assert i[k] == expected[k]
            assert set(i[:k]) == set(expected[:k])


@pytest.mark.parametrize("quantization", ["sq4_rotated", "sq4", "sq8"])
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_unordered_membership(data, metric, quantization):
    x, q = data
    idx = make_index(x, metric, quantization)
    k = 13
    for w, cap in [(k, 10), (28, None), (31, 45)]:
        kw = dict(candidate_width=w, expansion_budget=cap)
        ranked = idx.query_indices(q, k=w, **kw)
        for keep in [0, 1, 4, 6, 7, k - 1, k]:
            got = idx.query_indices_unordered(q, k=k, keep_approximate=keep, **kw)
            locked = (idx.query_indices_unordered(q, k=keep, keep_approximate=keep, **kw)
                      if keep else [[]] * len(q))
            for row, prefix, order in zip(got, locked, ranked):
                rest = [j for j in order if j not in prefix]
                assert set(row) == set(prefix) | set(rest[:k - keep])
        np.testing.assert_array_equal(idx.query_indices(q, k=k, **kw), ranked[:, :k])
        assert not idx._visited.any()


def test_budget_matches_unpruned_frontier(data):
    x, queries = data
    idx = make_index(x, "euclidean", "sq4")
    idx._sq_integer_query = False
    idx.prepare()
    codes = idx._sq_codes
    unpacked = np.stack((codes & 15, codes >> 4), axis=2).reshape(len(x), -1)
    decoded = idx._sq_offsets + idx._sq_scales * unpacked[:, :x.shape[1]]
    planes, offsets, children, leaves = stack_search_forest(idx._search_forest, len(x))
    graph = idx._search_graph
    for q in queries[:3]:
        distances = ((decoded - q) ** 2).sum(axis=1)
        start, end = _tree_leaf(q, 0, planes, offsets, children, idx.search_rng_state.copy())
        key = lambda j: (distances[j], j)
        for cap, width in [(1, 60), (5, 18), (18, 12), (75, 24), (1500, 32)]:
            visited = set(leaves[0, start:end])
            queue = set(visited)
            expanded = 0
            while expanded < cap and queue:
                batch = sorted(queue, key=key)[:min(1 if not expanded else 4, cap - expanded)]
                queue.difference_update(batch)
                expanded += len(batch)
                for v in batch:
                    new = set(graph.indices[graph.indptr[v]:graph.indptr[v + 1]]) - visited
                    queue.update(new)
                    visited.update(new)
            expected = idx._vertex_order[sorted(visited, key=key)[:width]]
            got = idx.query_indices(q[None], k=width, candidate_width=width, expansion_budget=cap)[0]
            assert set(got[got >= 0]) == set(expected)
            assert not idx._visited.any()


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "mips"])
def test_budget_reset_and_short_lists(data, metric):
    x, q = data
    idx = make_index(x, metric, "sq4")
    before = idx.query(q, k=12)
    opts = dict(k=300, candidate_width=340, expansion_budget=1)
    ids, d = idx.query(q, epsilon=0.0, **opts)
    np.testing.assert_array_equal(idx.query_indices(q, epsilon=1.0, **opts), ids)
    assert np.all((ids >= 0).sum(axis=1) < 300)
    assert (ids[:, 0] >= 0).all()
    assert np.isposinf(d[ids < 0]).all()
    np.testing.assert_array_equal(
        np.sort(idx.query_indices_unordered(q, **opts)), np.sort(ids)
    )
    for a, b in zip(idx.query(q, k=12), before):
        np.testing.assert_array_equal(a, b)
    assert not idx._visited.any()


@pytest.mark.parametrize("dim,rank", [(7, 1), (8, 8), (37, 8), (512, 8), (513, 1)])
def test_query_aware_adjustment(dim, rank):
    rng = np.random.default_rng(311)
    sample = rng.normal(size=(80, dim)).astype("f") + 1
    directions, var = query_moments(sample)
    assert directions.shape == (dim, rank)
    x = rng.normal(size=(15, dim)).astype("f")
    offsets, scales = fit_scalar_quantizer(x, 4)
    packed = encode(x, offsets, scales, 4)
    codes = np.stack((packed & 15, packed >> 4), axis=2).reshape(len(x), -1)[:, :dim].astype("f")
    # Brute-force the 16 choices for each coordinate with the same second moments.
    err = (offsets + scales * codes - x).astype("d")
    residual = err @ directions
    for j in range(dim):
        candidates = offsets[j] + scales[j] * np.arange(16) - x[:, j, None]
        change = candidates - err[:, j, None]
        trial = residual[:, None, :] + change[:, :, None] * directions[j]
        cost = np.sum(trial ** 2, axis=2) + var[j] * candidates ** 2
        best = np.argmin(cost, axis=1)
        residual = trial[np.arange(len(x)), best]
        codes[:, j] = best
    adjust_sq4(x, packed, offsets, scales, directions, var)
    actual = np.stack((packed & 15, packed >> 4), axis=2).reshape(len(x), -1)
    np.testing.assert_array_equal(actual[:, :dim], codes)


def test_query_aware_fit_and_update(data):
    x, q = data
    learn = x[:150] + 1
    plain = make_index(x, "mips", "sq4")
    plain.prepare()
    idx = make_index(x, "mips", "sq4")
    idx.prepare(query_sample=learn, query_aware_sq4=True)
    np.testing.assert_array_equal(idx._search_graph.indices, plain._search_graph.indices)
    assert not np.array_equal(idx._sq_codes, plain._sq_codes)
    assert not hasattr(idx, "_sq_moments")
    opts = dict(k=12, candidate_width=40, expansion_budget=22)
    got = idx.query_indices(q, **opts)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(idx)).query_indices(q, **opts), got)
    idx.update(xs_fresh=q / 2, query_sample=learn, query_aware_sq4=True)
    assert len(idx._sq_codes) == len(x) + len(q)
    assert (idx.query_indices(q, **opts) >= 0).all()


def test_rotated_duplicates_and_empty_queries(data):
    x, q = data
    rows = x.copy()
    rows[1:9] = rows[0]
    idx = make_index(rows, "dot")
    queries = np.stack([rows[0], np.zeros_like(rows[0]), q[0]])
    opts = dict(k=12, candidate_width=32, expansion_budget=25, keep_approximate=6)
    ids = idx.query_indices_unordered(queries, **opts)
    assert (ids[1] == -1).all()
    assert len(set(ids[0])) == 12
    assert (ids[0] < 9).sum() >= 6
    np.testing.assert_array_equal(idx.query_indices_unordered(queries, **opts), ids)
    assert not idx._visited.any()


def test_rotated_update_and_parallel_csr(data):
    x, q = data
    idx = make_index(x)
    idx.prepare()
    idx.update(xs_fresh=q)
    assert len(idx._sq_codes) == len(x) + len(q)
    opts = dict(k=9, candidate_width=30, expansion_budget=30, keep_approximate=5)
    serial = idx.query_indices_unordered(q, **opts)
    assert np.all((serial == (len(x) + np.arange(len(q)))[:, None]).any(axis=1))
    idx.parallel_batch_queries = True
    idx._graph_layout = "csr"
    parallel = pickle.loads(pickle.dumps(idx))
    np.testing.assert_array_equal(parallel.query_indices_unordered(q, **opts), serial)
    assert not parallel._visited.any()


def test_incompatible_modes(data):
    x, q = data
    for kwargs in [dict(metric="mips"), dict(quantization_dims=8)]:
        with pytest.raises(ValueError, match="sq4_rotated"):
            make_index(x, **kwargs)
    idx = make_index(x)
    with pytest.raises(ValueError, match="query_aware_sq4"):
        idx.prepare(query_sample=q, query_aware_sq4=True)
    with pytest.raises(ValueError, match="FP16"):
        make_index(x, precision="float32").query_indices_unordered(q)
    with pytest.raises(ValueError, match="mips"):
        make_index(x, "mips", "sq4").query_indices_unordered(q, keep_approximate=1)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="expansion_budget"):
            idx.query(q, expansion_budget=bad)
    for bad in (-1, 11, False, 0.5):
        with pytest.raises(ValueError, match="keep_approximate"):
            idx.query_indices_unordered(q, keep_approximate=bad)
