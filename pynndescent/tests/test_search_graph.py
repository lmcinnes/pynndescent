import numba
import numpy as np
import pytest
from scipy.sparse import csr_array

from pynndescent.search_graph import build_search_graph, permute_graph, permute_rows


def _reference(rows, dists, max_degree, order):
    """The previous scipy pipeline (forward CSR, maximum with the transpose,
    no diagonal, degree pruning, binarise, relabel)."""
    n = rows.shape[0]
    mask = rows >= 0
    forward = csr_array(
        (dists[mask], (np.repeat(np.arange(n), rows.shape[1])[mask.ravel()], rows[mask])),
        shape=(n, n),
    )
    graph = forward.maximum(forward.T.tocsr()).tocsr()
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    for i in range(n):
        row = graph.data[graph.indptr[i] : graph.indptr[i + 1]]
        if row.shape[0] > max_degree:
            cut = np.sort(row)[max_degree]
            row[row > cut] = 0.0
    graph.eliminate_zeros()
    graph = (graph != 0).astype(np.uint8)
    graph = graph[order][:, order].tocsr()
    graph.sort_indices()
    return graph.indptr, graph.indices, forward.data.min()


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("max_degree", [3, 8, 100])
def test_search_graph_matches_scipy_pipeline(seed, max_degree):
    rng = np.random.default_rng(seed)
    n, k = 600, 12
    rows = np.full((n, k), -1, dtype=np.int32)
    dists = np.full((n, k), np.inf, dtype=np.float32)
    for i in range(n):
        m = rng.integers(0, k + 1)
        rows[i, :m] = rng.choice(n, size=m, replace=False)  # may include i itself
        # rounded, partly negative and asymmetric distances: ties and zero results
        dists[i, :m] = np.round(rng.normal(1.0, 1.0, size=m), 1)
    order = rng.permutation(n)

    expected_indptr, expected_indices, expected_min = _reference(
        rows, dists, max_degree, order
    )
    original_threads = numba.get_num_threads()
    try:
        # numba cannot use more threads than NUMBA_NUM_THREADS (often only 2
        # on CI machines), so only try counts the machine allows
        max_threads = numba.config.NUMBA_NUM_THREADS
        for threads in sorted({t for t in (1, 3, original_threads) if t <= max_threads}):
            numba.set_num_threads(threads)
            indptr, indices, min_distance = build_search_graph(rows, dists, max_degree)
            indptr, indices = permute_graph(indptr, indices, order)
            np.testing.assert_array_equal(indptr, expected_indptr)
            np.testing.assert_array_equal(indices, expected_indices)
            assert min_distance == expected_min
    finally:
        numba.set_num_threads(original_threads)


def test_permute_rows():
    data = np.random.default_rng(0).normal(size=(100, 7)).astype(np.float32)
    order = np.random.default_rng(1).permutation(100)
    np.testing.assert_array_equal(permute_rows(data, order), data[order])


def _reference_diversify(rows, dists, distance):
    """Plain prune-with-probability-1 relative neighbourhood pruning."""
    eps = np.finfo(np.float32).eps
    out_rows = np.full_like(rows, -1)
    out_dists = np.full_like(dists, np.inf)
    for i in range(rows.shape[0]):
        kept = [(rows[i, 0], dists[i, 0])]
        for j in range(1, rows.shape[1]):
            u = rows[i, j]
            if u < 0:
                break
            if not any(dc > eps and distance(u, c) < dists[i, j] for c, dc in kept):
                kept.append((u, dists[i, j]))
        for m, (c, dc) in enumerate(kept):
            out_rows[i, m] = c
            out_dists[i, m] = dc
    return out_rows, out_dists


def _knn_rows(data_dense, k):
    from sklearn.neighbors import NearestNeighbors

    dists, rows = NearestNeighbors(n_neighbors=k).fit(data_dense).kneighbors(data_dense)
    rows = rows.astype(np.int32)
    dists = (dists**2).astype(np.float32)  # squared euclidean, as used internally
    rows[::7, -3:] = -1  # some short rows
    dists[::7, -3:] = np.inf
    return rows, dists


def test_diversify_matches_reference():
    from pynndescent.distances import squared_euclidean
    from pynndescent.pynndescent_ import diversify

    data = np.random.default_rng(0).normal(size=(400, 6)).astype(np.float32)
    rows, dists = _knn_rows(data, 15)
    expected = _reference_diversify(
        rows, dists, lambda a, b: squared_euclidean(data[a], data[b])
    )
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    result = diversify(rows.copy(), dists.copy(), data, squared_euclidean, rng_state, 1.0)
    np.testing.assert_array_equal(result[0], expected[0])
    np.testing.assert_array_equal(result[1], expected[1])


def test_sparse_diversify_matches_reference():
    from scipy.sparse import csr_matrix

    from pynndescent.sparse import diversify, sparse_squared_euclidean

    rng = np.random.default_rng(1)
    dense = rng.normal(size=(400, 20)).astype(np.float32)
    dense[rng.random(dense.shape) < 0.6] = 0.0
    data = csr_matrix(dense)
    data.sort_indices()
    rows, dists = _knn_rows(dense, 15)

    def row(a):
        return (
            data.indices[data.indptr[a] : data.indptr[a + 1]],
            data.data[data.indptr[a] : data.indptr[a + 1]],
        )

    expected = _reference_diversify(
        rows, dists, lambda a, b: sparse_squared_euclidean(*row(a), *row(b))
    )
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    result = diversify(
        rows.copy(), dists.copy(), data.indices, data.indptr, data.data,
        sparse_squared_euclidean, rng_state, 1.0,
    )
    np.testing.assert_array_equal(result[0], expected[0])
    np.testing.assert_array_equal(result[1], expected[1])


def test_partial_diversify_is_deterministic():
    from pynndescent.distances import squared_euclidean
    from pynndescent.pynndescent_ import diversify

    data = np.random.default_rng(2).normal(size=(2000, 6)).astype(np.float32)
    rows, dists = _knn_rows(data, 20)
    rng_state = np.array([5, 6, 7], dtype=np.int64)

    def run(p):
        return diversify(rows.copy(), dists.copy(), data, squared_euclidean, rng_state, p)

    original_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        single = run(0.5)
        numba.set_num_threads(original_threads)
        multi = run(0.5)
    finally:
        numba.set_num_threads(original_threads)
    np.testing.assert_array_equal(single[0], multi[0])

    n_full = (run(1.0)[0] >= 0).sum()
    n_half = (single[0] >= 0).sum()
    n_none = (run(0.0)[0] >= 0).sum()
    assert n_full < n_half < n_none == (rows >= 0).sum()


def test_padded_adjacency_rows_are_cache_aligned_and_match_csr():
    from pynndescent.search import padded_adjacency

    rng = np.random.default_rng(0)
    degrees = rng.integers(0, 41, size=500)
    degrees[7] = 0
    indptr = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int32)
    indices = rng.integers(0, 500, size=indptr[-1]).astype(np.int32)

    adjacency = padded_adjacency(indptr, indices)

    assert adjacency.dtype == np.int32 and adjacency.flags.c_contiguous
    assert adjacency.ctypes.data % 64 == 0
    assert adjacency.shape == (500, 48)  # max degree 40 rounded up to 16 slots
    for i in range(500):
        row = adjacency[i]
        np.testing.assert_array_equal(row[: degrees[i]], indices[indptr[i] : indptr[i + 1]])
        assert np.all(row[degrees[i] :] == -1)


@pytest.mark.parametrize(
    "kwds",
    [{}, {"metric": "cosine"}, {"quantization": "sq8"},
     {"quantization": "sq4", "quantization_dims": 8}],
)
def test_csr_graph_layout_searches_like_padded(kwds):
    from sklearn.datasets import make_blobs

    from pynndescent import NNDescent
    from pynndescent.search import graph_arrays

    X, _ = make_blobs(4000, 16, centers=20, random_state=0)
    X = X.astype(np.float32)
    Q = X[:200] + 0.05
    results = {}
    for layout in ("padded", "csr"):
        index = NNDescent(X, n_neighbors=10, random_state=1, **kwds)
        index._graph_layout = layout
        index.prepare()
        results[layout] = index.query(Q, k=10, epsilon=0.1)
    np.testing.assert_array_equal(results["padded"][0], results["csr"][0])
    np.testing.assert_allclose(results["padded"][1], results["csr"][1])

    g = index._search_graph
    adjacency, indptr, indices, lines = graph_arrays(g.indptr, g.indices, "csr")
    assert adjacency.shape == (0, np.diff(g.indptr).max())
    assert indptr.dtype == np.int64 and indices.dtype == np.int32 and lines == 1
    with pytest.raises(ValueError, match="graph layout"):
        graph_arrays(g.indptr, g.indices, "ragged")


def test_seed_heap_pops_in_heapq_order():
    import heapq

    from pynndescent.search import _grow_seeds, _seed_pop, _seed_push

    rng = np.random.default_rng(0)
    distances = rng.integers(0, 20, 400).astype(np.float32)  # many ties
    seed_d = np.empty(4, dtype=np.float32)
    seed_i = np.empty(4, dtype=np.int32)
    n_seeds = 0
    reference, popped, expected = [], [], []
    for candidate, d in enumerate(distances):
        if n_seeds == seed_d.shape[0]:
            seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
        n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, np.int32(candidate))
        heapq.heappush(reference, (float(d), candidate))
        if candidate % 3 == 2:
            popped.append((float(seed_d[0]), int(seed_i[0])))
            n_seeds = _seed_pop(seed_d, seed_i, n_seeds)
            expected.append(heapq.heappop(reference))
    while n_seeds > 0:
        popped.append((float(seed_d[0]), int(seed_i[0])))
        n_seeds = _seed_pop(seed_d, seed_i, n_seeds)
        expected.append(heapq.heappop(reference))
    assert seed_d.shape[0] >= 256
    assert popped == expected


@pytest.mark.parametrize("kwds", [{}, {"quantization": "sq8"}])
@pytest.mark.parametrize("parallel", [False, True])
def test_searches_leave_visited_clear(kwds, parallel):
    """Searches clear only what they marked (or everything, past the record's
    capacity): the visited set is clear after every query, and answers do not
    depend on what was searched before."""
    from sklearn.datasets import make_blobs

    from pynndescent import NNDescent
    from pynndescent.search import MARKED_CAPACITY

    X, _ = make_blobs(20000, 8, centers=20, random_state=0)
    X = X.astype(np.float32)
    Q = X[:100] + 0.05
    index = NNDescent(X, n_neighbors=10, random_state=1,
                      parallel_batch_queries=parallel, **kwds)
    index.prepare()
    first = index.query(Q, k=10, epsilon=0.1)
    assert not index._visited.any()
    n_sets = numba.get_num_threads() if parallel else 1
    assert index._visited.shape[0] == n_sets * (X.shape[0] // 8 + 1)
    # A wide search marks more vertices than the record holds.
    wide = index.query(Q[:3], k=10, epsilon=3.0)
    assert not index._visited.any()
    exact = np.argsort(((X[None, :, :] - Q[:3, None, :]) ** 2).sum(-1), axis=1)[:, :10]
    assert np.mean([len(np.intersect1d(a, b)) for a, b in zip(wide[0], exact)]) > 9.5
    singles = np.vstack([index.query(q[None], k=10, epsilon=0.1)[0] for q in Q])
    np.testing.assert_array_equal(singles, first[0])
    np.testing.assert_array_equal(index.query(Q, k=10, epsilon=0.1)[0], first[0])
    assert MARKED_CAPACITY < X.shape[0]


@pytest.mark.parametrize(
    "kwds",
    [{"quantization": "sq8"}, {"quantization": "sq4"},
     {"quantization": "sq8", "metric": "cosine"},
     {"quantization": "sq8", "quantization_dims": 4},
     {"quantization": "sq8", "metric": "dot"},
     {"quantization": "sq4", "metric": "mips"}],
)
def test_parallel_quantized_batch_matches_serial(kwds):
    from sklearn.datasets import make_blobs

    from pynndescent import NNDescent

    X, _ = make_blobs(6000, 12, centers=20, random_state=0)
    X = X.astype(np.float32)
    Q = X[:400] + 0.05
    results = {}
    for parallel in (False, True):
        index = NNDescent(X, n_neighbors=10, random_state=1,
                          parallel_batch_queries=parallel, **kwds)
        results[parallel] = index.query(Q, k=10, epsilon=0.1)
        assert not index._visited.any()
    np.testing.assert_array_equal(results[True][0], results[False][0])
    # The parallel build of the search may round differently (fastmath
    # vectorises it differently on some CPUs), so distances may differ in the
    # last bits.
    np.testing.assert_allclose(results[True][1], results[False][1], rtol=1e-4, atol=1e-6)
