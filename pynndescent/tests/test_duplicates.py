"""Data with identical rows: builds must link them and searches must find them."""
import numpy as np
import pytest
from scipy import sparse

from pynndescent import NNDescent, progressive_build
from pynndescent.duplicates import distinct_hub_degrees, duplicate_groups
from pynndescent.hub_tree import make_hub_search_tree
from pynndescent.progressive_build import (
    _link_duplicates,
    _renew_disordered_rows,
    usable_build_codes,
)

K = 15


def _with_copies(rows, copies, share, rng):
    """Shuffled ``rows`` with ``copies`` of the first ones, and each row's label."""
    n_groups = int(share * rows.shape[0] / copies)
    X = np.concatenate([rows] + [rows[:n_groups]] * (copies - 1))
    labels = np.concatenate(
        [np.arange(rows.shape[0])] + [np.arange(n_groups)] * (copies - 1)
    )
    order = rng.permutation(X.shape[0])
    return X[order], labels[order]


def _clusters(n, dim, spread, n_centres, rng):
    centres = rng.standard_normal((n_centres, dim))
    basis = rng.standard_normal((16, dim)) / 4
    noise = spread * rng.standard_normal((n, 16)) @ basis
    return (centres[rng.integers(n_centres, size=n)] + noise).astype(np.float32)


def _copies_found(indices, labels, k=K):
    """Share of each duplicated row's identical rows (at most k) it lists."""
    count = np.bincount(labels)[labels]
    rows = count > 1
    hits = (labels[indices] == labels[:, None]) & (indices >= 0)
    return (hits.sum(axis=1)[rows] / np.minimum(count, k)[rows]).mean()


def _recall(X, queries, indices, metric, k=K):
    X = X.astype(np.float64)
    queries = queries.astype(np.float64)
    if metric == "cosine":
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    d = (queries**2).sum(1)[:, None] + (X**2).sum(1)[None] - 2 * queries @ X.T
    kth = np.partition(d, k - 1, axis=1)[:, k - 1 : k]
    return ((np.take_along_axis(d, indices, 1) <= kth + 1e-9) & (indices >= 0)).mean()


def test_duplicate_groups():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 6)).astype(np.float32)
    X[:, 2] = 0.0
    X[[7, 31, 40]] = X[3]
    X[12] = X[11]
    X[31, 2] = -0.0
    for data in (X, sparse.csr_matrix(X), X.view(np.uint8)[:, 12:16] * 0 + 1):
        members, starts = duplicate_groups(data)
        groups = sorted(
            members[a:b].tolist() for a, b in zip(starts[:-1], starts[1:])
        )
        if data is X or sparse.issparse(data):
            assert groups == [[3, 7, 31, 40], [11, 12]]
        else:
            assert groups == [list(range(50))]
    members, starts = duplicate_groups(X[20:30])
    assert members.shape == (0,) and starts.tolist() == [0]


def test_one_hub_candidate_per_group():
    X = np.arange(12, dtype=np.float32).reshape(6, 2)
    degrees = np.array([4, 9, 0, 9, 2, 7], dtype=np.int32)
    assert distinct_hub_degrees(X, degrees) is degrees
    X[[1, 3, 4]] = 1.0
    ranked = distinct_hub_degrees(X, degrees)
    assert np.argsort(-ranked, kind="stable")[:4].tolist() == [1, 5, 0, 2]
    assert ranked[3] == ranked[4] == 0


@pytest.mark.parametrize("local_bytes", [0, 10**12])
def test_hub_tree_does_not_split_on_identical_hubs(local_bytes):
    rng = np.random.default_rng(1)
    X, _ = _with_copies(rng.standard_normal((2000, 12)).astype(np.float32), 2, 0.5, rng)
    graph = NNDescent(X, n_neighbors=K, random_state=0)._neighbor_graph[0]
    tree = make_hub_search_tree(X, graph, local_bytes=local_bytes)
    internal = tree.children[:, 0] > 0
    assert np.all(np.abs(tree.hyperplanes[internal]).max(axis=1) > 0)


@pytest.mark.parametrize("copies", [2, 40, 300])
@pytest.mark.parametrize("kind", ["dense", "cosine", "sparse", "sq8", "leaders"])
def test_queries_with_duplicates(kind, copies):
    rng = np.random.default_rng(2)
    rows = _clusters(4000, 32, 0.3, 40, rng)
    if kind == "sparse":
        rows[np.abs(rows) < 0.8] = 0.0
        rows[:, 0] += 3.0
    X, _ = _with_copies(rows, copies, 0.3, rng)
    metric = "cosine" if kind in ("cosine", "leaders") else "euclidean"
    options = {"sq8": {"quantization": "sq8"}, "leaders": {"tree_init": "leaders"}}
    data = sparse.csr_matrix(X) if kind == "sparse" else X
    index = NNDescent(
        data, metric=metric, n_neighbors=K, random_state=3, **options.get(kind, {})
    )
    sample = rng.choice(X.shape[0], 400, replace=False)
    indices, _ = index.query(data[sample], k=K)
    assert _recall(X, X[sample], indices, metric) > 0.97


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("spread", [1.0, 0.1, 0.01])
def test_progressive_build_finds_duplicates(metric, spread, monkeypatch):
    # Test the repair at the switch, not the float32 fallback
    monkeypatch.setattr(progressive_build, "COARSE_DISORDER", 1.0)
    # At the smaller spreads, points of a cluster are closer than the codes resolve
    rng = np.random.default_rng(4)
    X, labels = _with_copies(_clusters(5000, 256, spread, 8, rng), 3, 0.2, rng)
    index = NNDescent(
        X, metric=metric, n_neighbors=K, random_state=0, progressive_build=True
    )
    indices = index.neighbor_graph[0]
    assert _copies_found(indices, labels) == 1.0
    sample = rng.choice(X.shape[0], 300, replace=False)
    assert _recall(X, X[sample], indices[sample], metric) > 0.93


@pytest.mark.parametrize("tree_init", [True, "leaders"])
@pytest.mark.parametrize("spread, coarse", [(1.0, False), (0.03, True), (0.01, True)])
def test_coarse_codes_fall_back_to_float(tree_init, spread, coarse, capsys):
    rng = np.random.default_rng(6)
    X, labels = _with_copies(_clusters(5000, 256, spread, 8, rng), 3, 0.2, rng)
    index = NNDescent(
        X, metric="cosine", n_neighbors=K, random_state=0, tree_init=tree_init,
        progressive_build=True, verbose=True,
    )
    output = capsys.readouterr().out
    assert ("too coarse" in output) == coarse
    assert ("(sq8)" in output) != coarse
    indices = index.neighbor_graph[0]
    assert _copies_found(indices, labels) == 1.0
    sample = rng.choice(X.shape[0], 300, replace=False)
    assert _recall(X, X[sample], indices[sample], "cosine") > 0.95


def test_coarse_check_needs_usable_leaves():
    X = np.random.default_rng(0).standard_normal((6, 8)).astype(np.float32)
    leaves = np.array([[0, 1, -1], [2, 3, -1], [4, 5, -1]], dtype=np.int32)
    assert usable_build_codes(X, leaves, 2, 1) is not None


def test_only_disordered_rows_are_renewed():
    indices = np.tile(np.arange(10, 15, dtype=np.int32), (3, 1))
    exact = np.tile(np.arange(5, 0, -1, dtype=np.float32), (3, 1))
    approx = exact + np.float32(0.25)  # same order
    approx[1] = approx[1, ::-1]
    approx[2] = 1.0  # not ordered at all
    flags = np.zeros((3, 5), dtype=np.uint8)
    _renew_disordered_rows(indices, approx, indices, exact, flags, 0.1)
    assert flags.tolist() == [[0] * 5, [1] * 5, [1] * 5]


def test_link_duplicates_keeps_nearer_entries():
    X = np.zeros((4, 3), dtype=np.float32)
    X[3] = 1.0
    indices = np.full((4, 2), 3, dtype=np.int32)
    indices[:, 0] = -1
    distances = np.array([[np.inf, 3.0]] * 4, dtype=np.float32)
    flags = np.zeros((4, 2), dtype=np.uint8)
    members, starts = duplicate_groups(X)
    _link_duplicates(indices, distances, flags, X, members, starts, 1)
    for p in range(3):
        assert set(indices[p]) == {0, 1, 2} - {p}
        assert np.all(distances[p] == 0.0)
    assert indices[3].tolist() == [-1, 3]
