"""Coverage, scoring, heap ownership, and integration of the leader initializer."""
import pickle

import numba
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone

from pynndescent import NNDescent, PyNNDescentTransformer, leader_init, leader_join
from pynndescent.integer_dot import dot4x4_u8, dot4x4_u4
from pynndescent.kernels import KERNEL_ALT_DOT
from pynndescent.progressive_build import (
    _join_candidates_alternative_dot,
    encode_sq8_build,
)
from pynndescent.utils import make_heap


def vectors(n, d=67):
    x = np.random.default_rng(682).uniform(0, 1, (n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


@pytest.mark.parametrize("same", [True, False])
def test_membership_count_and_skew(same):
    x = vectors(729)
    if same:
        x[:] = x[0]
    leaves = leader_init.make_leader_leaves(x, 11)
    np.testing.assert_array_equal(leaves, leader_init.make_leader_leaves(x, 11))
    assert leaves.shape[1] == leader_init.LEAF_CAP
    members = leaves[leaves >= 0]
    assert members.max() < len(x)
    counts = np.bincount(members, minlength=len(x))
    assert (counts >= 4).all() and (counts <= 8).all()
    labels = leader_join.leaf_memberships(leaves, len(x))
    for i, row in enumerate(leaves):
        ids = row[row >= 0]
        assert len(ids) == len(np.unique(ids)) > 0
        assert (labels[ids] == i).any(axis=1).all()


@numba.njit
def integer_tiles(codes, queries):
    return (
        dot4x4_u8(
            codes,
            5,
            3,
            0,
            2,
            queries[0, :1],
            queries[1, :1],
            queries[2, :1],
            queries[3, :1],
        ),
        dot4x4_u4(codes, 5, 3, 0, 2, queries[0], queries[1], queries[2], queries[3]),
    )


@pytest.mark.parametrize("width", [64, 192, 768])
def test_integer_tiles(width):
    rng = np.random.default_rng(83)
    codes = rng.integers(0, 256, size=(6, width), dtype=np.uint8)
    queries = rng.integers(-128, 128, size=(4, 2, width), dtype=np.int8)
    u8, u4 = integer_tiles(codes, queries)
    q = queries.astype(np.int32)
    c = codes[[5, 3, 0, 2]].astype(np.int32).T
    np.testing.assert_array_equal(np.reshape(u8, (4, 4)), q[:, 0] @ c)
    np.testing.assert_array_equal(
        np.reshape(u4, (4, 4)), q[:, 0] @ (c & 15) + q[:, 1] @ (c >> 4)
    )


@pytest.mark.parametrize("sq8", [False, True])
def test_writer_across_batches_and_tail_tiles(sq8):
    x = vectors(43)
    rng = np.random.default_rng(39)
    leaves = np.full((53, 17), -1, np.int32)
    for i, row in enumerate(leaves):
        length = 1 + i % 17
        row[:length] = rng.choice(len(x), length, replace=False)
    leaves[-1] = leaves[16]
    kwargs = dict(data=x)
    if sq8:
        codes, w, meta = encode_sq8_build(x, KERNEL_ALT_DOT)
        kwargs = dict(sq8=(codes, w, meta, 0))
    heap = make_heap(len(x), len(x) - 1)
    leader_join.join_leaves(heap, leaves, 1, **kwargs)
    parallel = make_heap(len(x), len(x) - 1)
    leader_join.join_leaves(parallel, leaves, 3, **kwargs)
    for a, b in zip(heap, parallel):
        np.testing.assert_array_equal(a, b)

    # Independent ordered reference. The earlier column supplies the query
    # even when updating the heap of the later column.
    expected = [{} for _ in x]
    for row in leaves:
        valid = row[row >= 0]
        for i, p in enumerate(valid):
            for q in valid[i + 1 :]:
                if sq8:
                    s = w[p, 0].astype(np.int32) @ codes[q].astype(np.int32)
                    dot = 1.0 - (float(meta[p, 1]) + float(meta[p, 2]) * int(s))
                else:
                    dot = x[p] @ x[q]
                expected[p].setdefault(q, -np.log2(dot))
                expected[q].setdefault(p, -np.log2(dot))
    ids, dist, flags = heap
    for i, row in enumerate(ids):
        use = row >= 0
        assert len(expected[i]) == use.sum()
        assert set(row[use]) == set(expected[i])
        assert flags[i, use].all()
        np.testing.assert_allclose(
            dist[i, use], [expected[i][j] for j in row[use]], atol=2e-6
        )


def test_sq8_leaf_and_candidate_joins_round_identically():
    # Nonmultiples of four exercise both the tiled and scalar conversions.
    n = 19
    arrays = encode_sq8_build(vectors(n), KERNEL_ALT_DOT)
    row = np.arange(n, dtype=np.int32).reshape(1, n)
    scores = np.empty((1, n, n), np.float32)
    leader_join._score_sq8(*arrays, 0, row, np.array([n], np.int32), scores)

    # Unique labels disable all rejections in the masked join.
    labels = leader_join.leaf_memberships(row.T.copy(), n)
    scratch = np.zeros((1, leader_join.N_BINS), np.uint64)
    order = np.array([0], np.int32)
    updates = np.empty((1, n * n, 3), np.float32)
    counts = np.zeros(1, np.int32)
    thresholds = np.full((n, 1), np.inf, np.float32)
    args = (updates, counts, row[:, :7], row[:, 7:], thresholds, *arrays, 0)
    expected = np.concatenate([scores[0, i, i + 1 :] for i in range(7)])
    _join_candidates_alternative_dot(*args, 1, order)
    np.testing.assert_array_equal(updates[0, : counts[0], 2], expected)
    leader_join.join_sq8(*args, order, labels, scratch)
    np.testing.assert_array_equal(updates[0, : counts[0], 2], expected)


@pytest.mark.parametrize("sq8", [False, True])
def test_full_64_bit_mask_with_holes(sq8):
    x = vectors(64)
    leaf = np.arange(64, dtype=np.int32).reshape(-1, 4)
    labels = leader_join.leaf_memberships(leaf, 64)
    scratch = np.zeros((2, leader_join.N_BINS), np.uint64)
    new = np.arange(32, dtype=np.int32)[None, :]
    old = new + 32
    ids = np.concatenate((new[0], old[0]))
    updates = np.empty((2, 1520, 3), np.float32)
    counts = np.zeros(2, np.int32)
    d = np.full((64, 1), np.inf, np.float32)
    fn = leader_join.join_sq8 if sq8 else leader_join.join_float
    arrays = encode_sq8_build(x, KERNEL_ALT_DOT) if sq8 else (x, x, x)
    for _ in range(2):
        fn(
            updates,
            counts,
            new,
            old,
            d,
            *arrays,
            0,
            np.array([0], np.int32),
            labels,
            scratch,
        )
        expected = [
            (a, b)
            for i, a in enumerate(ids[:32])
            if a >= 0
            for b in ids[i + 1 :]
            if b >= 0 and a // 4 != b // 4
        ]
        assert counts.sum() == len(expected)
        np.testing.assert_array_equal(
            updates[0, : counts[0], :2].view(np.int32), expected
        )
        assert not scratch.any()
        new[0, 5] = old[0, 7] = ids[5] = ids[39] = -1


@pytest.mark.parametrize(
    "n,build_width,expected",
    [
        (99_999, 30, True),
        (100_000, 32, "leaders"),
        (100_000, 33, True),
        (1_000_000, 60, "leaders"),
    ],
)
def test_shard_selection(n, build_width, expected):
    data = np.empty((n, 0), np.float32)
    mode = leader_init.resolve_tree_init(
        "auto",
        data,
        "cosine",
        None,
        None,
        200,
        "auto",
        None,
        False,
        shard_width=build_width,
    )
    assert mode == expected


def test_auto_selection(monkeypatch):
    x = vectors(233)

    def select(**kw):
        return NNDescent(x, n_neighbors=10, n_iters=1, random_state=42, **kw).tree_init

    assert select(metric="cosine") is True
    monkeypatch.setattr(leader_init, "MIN_LEADER_ROWS", len(x))
    assert select(metric="cosine") == "leaders"
    assert select(metric="dot") == "leaders"
    assert select(metric="euclidean") is True
    assert select(metric="cosine", tree_init=True) is True
    assert select(metric="cosine", tree_init=False) is False
    assert select(metric="cosine", n_trees=3) is True
    assert select(metric="cosine", leaf_size=30) is True
    assert select(metric="cosine", tree_codes=False) is True
    with pytest.raises(ValueError, match="tree_init"):
        select(tree_init="invalid")
    with pytest.raises(ValueError, match="dense cosine"):
        select(tree_init="leaders")
    with pytest.raises(ValueError, match="dense cosine"):
        NNDescent(csr_matrix(x), metric="cosine", tree_init="leaders")


@pytest.mark.parametrize(
    "progressive,m,width", [(False, 32, 20), (True, 32, 10), (True, 35, 18)]
)
def test_public_leader_build_and_update(progressive, m, width):
    x = vectors(490)
    idx = NNDescent(
        x,
        metric="cosine",
        tree_init="leaders",
        random_state=16,
        n_neighbors=15,
        progressive_build=progressive,
        propagation_width=width,
        max_candidates=m,
        n_jobs=2,
    )
    ii, dd = idx.neighbor_graph
    assert ii.shape == dd.shape == (len(x), 15)
    assert (ii[:, 0] == np.arange(len(x))).all()
    assert (ii >= 0).all() and (np.diff(dd, axis=1) >= 0).all()
    np.testing.assert_allclose(dd, 1 - np.einsum("ij,ikj->ik", x, x[ii]), atol=2e-6)
    assert idx.query(x[:2], k=5)[0].shape == (2, 5)
    idx = pickle.loads(pickle.dumps(idx))
    idx.update(xs_fresh=vectors(3))
    assert idx._neighbor_graph[0].shape == (len(x) + 3, 15)
    assert idx.query(x[:2], k=5)[0].shape == (2, 5)


def test_transformer_leaders():
    transformer = PyNNDescentTransformer(
        metric="cosine", tree_init="leaders", random_state=321
    )
    fit = clone(transformer).fit(vectors(330), compress_index=False)
    assert fit.index_.tree_init == "leaders"
