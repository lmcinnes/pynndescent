import numba
import pytest
import numpy as np
from numpy.testing import assert_array_equal, assert_array_almost_equal
import pynndescent.distances as dist
from pynndescent import NNDescent
import pynndescent.sparse as spdist
from scipy import stats
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import BallTree
from sklearn.preprocessing import normalize


# Reference spellings accepted by current scikit-learn versions.
BINARY_REFERENCE_METRICS = {"matching": "hamming", "sokalmichener": "rogerstanimoto"}


@pytest.mark.parametrize(
    "metric",
    [
        "euclidean",
        "manhattan",
        "chebyshev",
        "minkowski",
        "hamming",
        "canberra",
        "braycurtis",
        "cosine",
        "correlation",
    ],
)
def test_spatial_check(spatial_data, metric):
    dist_matrix = pairwise_distances(spatial_data, metric=metric)
    # scipy is bad sometimes
    if metric == "braycurtis":
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0
    if metric in ("cosine", "correlation"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 1.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0
    dist_function = dist.named_distances[metric]
    test_matrix = np.array(
        [
            [
                dist_function(spatial_data[i], spatial_data[j])
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match for metric {}".format(metric),
    )


@pytest.mark.parametrize(
    "metric",
    [
        "jaccard",
        "matching",
        "dice",
        "rogerstanimoto",
        "russellrao",
        "sokalmichener",
        "sokalsneath",
        "yule",
    ],
)
def test_binary_check(binary_data, metric):
    reference_metric = BINARY_REFERENCE_METRICS.get(metric, metric)
    dist_matrix = pairwise_distances(binary_data, metric=reference_metric)
    if metric in ("jaccard", "dice", "sokalsneath", "yule"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0
    if metric == "russellrao":
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0
    dist_function = dist.named_distances[metric]
    test_matrix = np.array(
        [
            [
                dist_function(binary_data[i], binary_data[j])
                for j in range(binary_data.shape[0])
            ]
            for i in range(binary_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match for metric {}".format(metric),
    )


@pytest.mark.parametrize(
    "metric",
    [
        "euclidean",
        "manhattan",
        "chebyshev",
        "minkowski",
        "hamming",
        "canberra",
        "cosine",
        "braycurtis",
        "correlation",
    ],
)
def test_sparse_spatial_check(sparse_spatial_data, metric, decimal=6):
    if metric in spdist.sparse_named_distances:
        dist_matrix = pairwise_distances(
            np.asarray(sparse_spatial_data.todense()).astype(np.float32), metric=metric
        )
    if metric in ("braycurtis", "dice", "sokalsneath", "yule"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0
    if metric in ("cosine", "correlation", "russellrao"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 1.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0

    dist_function = spdist.sparse_named_distances[metric]
    if metric in spdist.sparse_need_n_features:
        test_matrix = np.array(
            [
                [
                    dist_function(
                        sparse_spatial_data[i].indices,
                        sparse_spatial_data[i].data,
                        sparse_spatial_data[j].indices,
                        sparse_spatial_data[j].data,
                        sparse_spatial_data.shape[1],
                    )
                    for j in range(sparse_spatial_data.shape[0])
                ]
                for i in range(sparse_spatial_data.shape[0])
            ]
        )
    else:
        test_matrix = np.array(
            [
                [
                    dist_function(
                        sparse_spatial_data[i].indices,
                        sparse_spatial_data[i].data,
                        sparse_spatial_data[j].indices,
                        sparse_spatial_data[j].data,
                    )
                    for j in range(sparse_spatial_data.shape[0])
                ]
                for i in range(sparse_spatial_data.shape[0])
            ]
        )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Sparse distances don't match for metric {}".format(metric),
        decimal=decimal,
    )


@pytest.mark.parametrize(
    "metric",
    [
        "jaccard",
        "matching",
        "dice",
        "rogerstanimoto",
        "russellrao",
        "sokalmichener",
        "sokalsneath",
    ],
)
def test_sparse_binary_check(sparse_binary_data, metric):
    if metric in spdist.sparse_named_distances:
        reference_metric = BINARY_REFERENCE_METRICS.get(metric, metric)
        dist_matrix = pairwise_distances(
            np.asarray(sparse_binary_data.todense()), metric=reference_metric
        )
    if metric in ("jaccard", "dice", "sokalsneath"):
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 0.0
    if metric == "russellrao":
        dist_matrix[np.where(~np.isfinite(dist_matrix))] = 1.0
        # And because distance between all zero vectors should be zero
        dist_matrix[10, 11] = 0.0
        dist_matrix[11, 10] = 0.0


    dist_function = spdist.sparse_named_distances[metric]
    if metric in spdist.sparse_need_n_features:
        test_matrix = np.array(
            [
                [
                    dist_function(
                        sparse_binary_data[i].indices,
                        sparse_binary_data[i].data,
                        sparse_binary_data[j].indices,
                        sparse_binary_data[j].data,
                        sparse_binary_data.shape[1],
                    )
                    for j in range(sparse_binary_data.shape[0])
                ]
                for i in range(sparse_binary_data.shape[0])
            ]
        )
    else:
        test_matrix = np.array(
            [
                [
                    dist_function(
                        sparse_binary_data[i].indices,
                        sparse_binary_data[i].data,
                        sparse_binary_data[j].indices,
                        sparse_binary_data[j].data,
                    )
                    for j in range(sparse_binary_data.shape[0])
                ]
                for i in range(sparse_binary_data.shape[0])
            ]
        )

    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Sparse distances don't match for metric {}".format(metric),
    )


def test_seuclidean(spatial_data):
    v = np.abs(np.random.randn(spatial_data.shape[1]))
    dist_matrix = pairwise_distances(spatial_data, metric="seuclidean", V=v)
    test_matrix = np.array(
        [
            [
                dist.standardised_euclidean(spatial_data[i], spatial_data[j], v)
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match for metric seuclidean",
    )


def test_weighted_minkowski(spatial_data):
    v = np.linspace(0.1, 2, spatial_data.shape[1])
    dist_matrix = pairwise_distances(spatial_data, metric="minkowski", w=v, p=3)
    test_matrix = np.array(
        [
            [
                dist.weighted_minkowski(spatial_data[i], spatial_data[j], v, p=3)
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match for metric weighted_minkowski",
    )


def test_mahalanobis(spatial_data):
    v = np.cov(np.transpose(spatial_data))
    dist_matrix = pairwise_distances(spatial_data, metric="mahalanobis", VI=v)
    test_matrix = np.array(
        [
            [
                dist.mahalanobis(spatial_data[i], spatial_data[j], v)
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match for metric mahalanobis",
    )


def test_haversine(spatial_data):
    tree = BallTree(spatial_data[:, :2], metric="haversine")
    dist_matrix, _ = tree.query(spatial_data[:, :2], k=spatial_data.shape[0])
    test_matrix = np.array(
        [
            [
                dist.haversine(spatial_data[i, :2], spatial_data[j, :2])
                for j in range(spatial_data.shape[0])
            ]
            for i in range(spatial_data.shape[0])
        ]
    )
    test_matrix.sort(axis=1)
    assert_array_almost_equal(
        test_matrix,
        dist_matrix,
        err_msg="Distances don't match for metric haversine",
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("latitude", [-89.0, -85.0, 85.0, 89.0])
def test_haversine_antipodal(dtype, latitude):
    x = np.deg2rad(np.array([latitude, 15.0], dtype=dtype))
    y = np.deg2rad(np.array([-latitude, -165.0], dtype=dtype))

    assert dist.haversine(x, y) == pytest.approx(np.pi, abs=1e-6)
    assert dist.haversine(y, x) == pytest.approx(np.pi, abs=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "x, y, expected",
    [
        ([0.0, 0.0], [0.0, 0.0], 0.0),
        ([0.0, 0.0], [0.0, 90.0], np.pi / 2),
        ([0.0, 0.0], [90.0, 0.0], np.pi / 2),
    ],
)
def test_haversine_regular_points(dtype, x, y, expected):
    x = np.deg2rad(np.array(x, dtype=dtype))
    y = np.deg2rad(np.array(y, dtype=dtype))

    assert dist.haversine(x, y) == pytest.approx(expected, abs=1e-6)


def test_spearmanr():
    x = np.random.randn(100)
    y = np.random.randn(100)

    scipy_expected = stats.spearmanr(x, y)
    r = dist.spearmanr(x, y)
    assert_array_almost_equal(r, 1 - scipy_expected.correlation)


def test_alternative_distances():

    for distname in dist.fast_distance_alternatives:

        alt_dist = dist.fast_distance_alternatives[distname]["dist"]
        correction = dist.fast_distance_alternatives[distname]["correction"]

        if distname == "bit_jaccard":
            true_dist = dist.named_distances["jaccard"]

            for i in range(100):
                x = np.random.random(30).astype(np.float32)
                y = np.random.random(30).astype(np.float32)
                x[x < 0.25] = 0.0
                y[y < 0.25] = 0.0

                mask_x = (x != 0.0)
                mask_y = (y != 0.0)

                packed_mask_x = np.packbits(mask_x)
                packed_mask_y = np.packbits(mask_y)

                true_distance = true_dist(x, y)
                corrected_alt_distance = correction(alt_dist(packed_mask_x, packed_mask_y))

                assert np.isclose(true_distance, corrected_alt_distance)
        else:
            true_dist = dist.named_distances[distname]

            for i in range(100):
                x = np.random.random(30).astype(np.float32)
                y = np.random.random(30).astype(np.float32)
                x[x < 0.25] = 0.0
                y[y < 0.25] = 0.0
                if distname == "dot":
                    # dot expects unit vectors, as NNDescent normalizes them.
                    x /= np.linalg.norm(x)
                    y /= np.linalg.norm(y)

                true_distance = true_dist(x, y)
                corrected_alt_distance = correction(alt_dist(x, y))

                assert np.isclose(true_distance, corrected_alt_distance)


def test_correct_alternative_cosine_is_not_negative():
    # float32 rounding can put a cosine just above 1, giving a slightly
    # negative alternative distance (#214).
    assert dist.correct_alternative_cosine(np.float32(-1e-7)) == 0.0


def test_jensen_shannon():
    test_data = np.random.random(size=(10, 50))
    test_data = normalize(test_data, norm="l1")
    for i in range(test_data.shape[0]):
        for j in range(i + 1, test_data.shape[0]):
            m = (test_data[i] + test_data[j]) / 2.0
            p = test_data[i]
            q = test_data[j]
            d1 = (
                -np.sum(m * np.log(m))
                + (np.sum(p * np.log(p)) + np.sum(q * np.log(q))) / 2.0
            )
            d2 = dist.jensen_shannon_divergence(p, q)
            assert np.isclose(d1, d2, rtol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_smoothed_divergences_on_zero_and_empty_histograms(dtype):
    x = np.zeros(3, dtype=dtype)
    y = np.array([0, 9, 1, 9, 2], dtype=dtype)[::2]
    px = np.full(3, 1 / 3)
    py = y.astype(np.float64) + dist.FLOAT32_EPS
    py /= py.sum()
    m = (px + py) / 2

    js = dist.jensen_shannon_divergence
    skl = dist.symmetric_kl_divergence
    assert js(x, y) == pytest.approx((stats.entropy(px, m) + stats.entropy(py, m)) / 2)
    assert skl(x, y) == pytest.approx(stats.entropy(px, py) + stats.entropy(py, px))
    assert js(x[:0], y[:0]) == 0.0
    assert skl(x[:0], y[:0]) == 0.0


def test_sparse_jensen_shannon():
    test_data = np.random.random(size=(10, 100))
    # sparsify
    test_data[test_data <= 0.5] = 0.0
    sparse_test_data = csr_matrix(test_data)
    sparse_test_data = normalize(sparse_test_data, norm="l1")
    test_data = normalize(test_data, norm="l1")

    for i in range(test_data.shape[0]):
        for j in range(i + 1, test_data.shape[0]):
            m = (test_data[i] + test_data[j]) / 2.0
            p = test_data[i]
            q = test_data[j]
            d1 = (
                -np.sum(m[m > 0] * np.log(m[m > 0]))
                + (
                    np.sum(p[p > 0] * np.log(p[p > 0]))
                    + np.sum(q[q > 0] * np.log(q[q > 0]))
                )
                / 2.0
            )
            d2 = spdist.sparse_jensen_shannon_divergence(
                sparse_test_data[i].indices,
                sparse_test_data[i].data,
                sparse_test_data[j].indices,
                sparse_test_data[j].data,
            )
            assert np.isclose(d1, d2, rtol=1e-3)


@pytest.mark.parametrize("x, scale", [([3.0, 5.0, 7.0], 7.0), ([0.2, 0.3, 0.5], 2.0)])
def test_hellinger_proportional_inputs(x, scale):
    # float32 rounding can put the overlap of proportional rows just above 1,
    # which made the square root return NaN.
    x = np.array(x, dtype=np.float32)
    y = (scale * x).astype(np.float32)

    assert np.isclose(dist.hellinger(x, y), 0.0, atol=1e-3)
    assert dist.correct_alternative_hellinger(dist.alternative_hellinger(x, y)) == 0.0
    assert dist.correct_alternative_hellinger(np.float32(-1e-7)) == 0.0


@pytest.mark.parametrize("metric", [dist.kantorovich, dist.sinkhorn])
def test_default_transport_cost(metric):
    x = np.array([1.0, 0.0])
    y = np.array([0.0, 1.0])
    assert metric(x, y) == pytest.approx(1.0)

    # Only bin 2 overlaps, despite both distributions having two occupied bins.
    x = np.array([3.0, 0.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 2.0, 2.0])
    assert metric(x, y) == pytest.approx(metric(x, y, 1.0 - np.eye(4)))


@pytest.mark.parametrize("metric", [dist.kantorovich, dist.sinkhorn])
def test_transport_cost_shape(metric):
    x = np.array([1.0, 0.0])
    y = np.array([0.0, 0.0, 2.0])
    cost = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert metric(x, y, cost) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="Cost matrix"):
        metric(x, y, np.ones((3, 3)))
    with pytest.raises(ValueError, match="Cost matrix"):
        metric(x, y, cost.ravel())


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 0.5])
def test_wasserstein_1d(p):
    test_data = np.random.random(size=(10, 100))
    # sparsify
    test_data[test_data <= 0.5] = 0.0
    sparse_test_data = csr_matrix(test_data)

    for i in range(test_data.shape[0]):
        for j in range(i + 1, test_data.shape[0]):
            d1 = dist.wasserstein_1d(test_data[i], test_data[j], p)
            d2 = spdist.sparse_wasserstein_1d(
                sparse_test_data[i].indices,
                sparse_test_data[i].data,
                sparse_test_data[j].indices,
                sparse_test_data[j].data,
                p,
            )
            assert np.isclose(d1, d2)


def test_sparse_wasserstein_1d_widely_spaced_bins():
    # Both CDFs reach 1/2 by bin 1 and stay equal across the gap.
    i1 = np.array([0, 1, 10_000_000], dtype=np.int32)
    i2 = np.array([0, 10_000_000], dtype=np.int32)
    x = np.array([1, 2, 3], dtype=np.float32)
    y = np.array([3, 3], dtype=np.float32)

    expected = stats.wasserstein_distance(i1, i2, x, y)
    assert spdist.sparse_wasserstein_1d(i1, x, i2, y) == pytest.approx(expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize(
    "x,y,centered_difference",
    [
        ([1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, -1]),
        (
            [1, 3, 0, 2, 0],
            [0, 1, 2, 0, 5],
            [-1 / 8, 1 / 4, 0, 1 / 3, -7 / 24],
        ),
    ],
)
def test_circular_kantorovich_centering(dtype, p, x, y, centered_difference):
    x = np.asarray(x, dtype=dtype)
    y = np.asarray(y, dtype=dtype)
    # Analytically centered CDF differences, independent of the implementation.
    expected = np.linalg.norm(centered_difference, ord=p)
    result = dist.circular_kantorovich(x, y, p)
    assert result == pytest.approx(expected, abs=1e-6)
    assert dist.circular_kantorovich(y, x, p) == pytest.approx(result, abs=1e-6)
    for shift in range(1, x.size):
        assert dist.circular_kantorovich(
            np.roll(x, shift), np.roll(y, shift), p
        ) == pytest.approx(result, abs=1e-6)
    assert dist.circular_kantorovich(x, x, p) == pytest.approx(0.0, abs=1e-6)
    assert dist.circular_kantorovich(3 * x, 5 * y, p) == pytest.approx(result, abs=1e-6)


def test_bit_hamming():
    test_data = np.random.randint(0, 255, size=(10, 100), dtype=np.uint8)
    unpacked_data = np.zeros(
        (test_data.shape[0], test_data.shape[1] * 8), dtype=np.float32
    )
    for i in range(unpacked_data.shape[0]):
        for j in range(unpacked_data.shape[1]):
            unpacked_data[i, j] = (test_data[i, j // 8] & (1 << (j % 8))) > 0

    all_pairs = pairwise_distances(unpacked_data, metric="hamming")
    for i in range(test_data.shape[0]):
        for j in range(i + 1, test_data.shape[0]):
            d1 = dist.bit_hamming(test_data[i], test_data[j]) / (test_data.shape[1] * 8)
            d2 = all_pairs[i, j]
            assert np.isclose(d1, d2)


def test_bit_jaccard():
    test_data = np.random.randint(0, 255, size=(10, 100), dtype=np.uint8)
    unpacked_data = np.zeros(
        (test_data.shape[0], test_data.shape[1] * 8), dtype=np.float32
    )
    for i in range(unpacked_data.shape[0]):
        for j in range(unpacked_data.shape[1]):
            unpacked_data[i, j] = (test_data[i, j // 8] & (1 << (j % 8))) > 0

    all_pairs = pairwise_distances(unpacked_data, metric="jaccard")
    for i in range(test_data.shape[0]):
        for j in range(i + 1, test_data.shape[0]):
            d1 = 1.0 - pow(2.0, -dist.bit_jaccard(test_data[i], test_data[j]))
            d2 = all_pairs[i, j]
            assert np.isclose(d1, d2)


F4 = numba.float32[::1]
U1 = numba.uint8[::1]
I4 = numba.int32[::1]
DENSE_F4 = [
    "alternative_cosine",
    "alternative_dot",
    "alternative_hellinger",
    "alternative_inner_product",
    "alternative_jaccard",
    "dot",
    "hellinger",
    "inner_product",
    "proxy_circular_kantorovich",
    "proxy_inner_product",
    "proxy_jensen_shannon",
    "proxy_kantorovich",
    "proxy_sinkhorn",
    "proxy_symmetric_kl",
    "proxy_wasserstein_1d",
    "squared_euclidean",
]
QUANTIZED_F4 = [
    "quantized_uint4_alternative_cosine",
    "quantized_uint4_alternative_dot",
    "quantized_uint4_sq_euclidean",
    "quantized_uint8_alternative_cosine",
    "quantized_uint8_alternative_dot",
    "quantized_uint8_sq_euclidean",
]
SPARSE_F4 = [
    "sparse_alternative_jaccard",
    "sparse_bray_curtis",
    "sparse_dot_product",
    "sparse_squared_euclidean",
]


@pytest.mark.parametrize(
    "kernel,args,return_type",
    [(getattr(dist, name), (F4, F4), numba.float32) for name in DENSE_F4]
    + [(getattr(dist, name), (F4, U1, F4), numba.float32) for name in QUANTIZED_F4]
    + [
        (getattr(dist, name), (U1, U1), numba.float32)
        for name in ("bit_hamming", "bit_jaccard")
    ]
    + [(getattr(spdist, name), (I4, F4, I4, F4), numba.float32) for name in SPARSE_F4]
    + [(spdist.fast_intersection_size, (I4, I4), numba.int32)],
)
def test_lazy_kernel_return_types(kernel, args, return_type):
    # Kernels compile on first use, so their return dtype comes from inference
    # rather than an explicit signature; callers compare against float32 heaps.
    kernel.compile(args)
    assert kernel.overloads[args].signature.return_type == return_type


def test_tsss_matches_definition():
    # https://github.com/lmcinnes/pynndescent/issues/233
    # TS-SS (Heidarian & Dinneen, 2016) is the product of the triangle area
    # |x||y|sin(theta)/2 and the sector area pi*(ED + MD)^2*theta/360 with theta
    # in degrees, i.e. (ED + MD)^2*theta/2 with theta in radians.
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 0.5, 1.0])
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)
    theta = np.arccos(x @ y / (norm_x * norm_y)) + np.radians(10)
    triangle = norm_x * norm_y * np.sin(theta) / 2
    sector = (np.linalg.norm(x - y) + abs(norm_x - norm_y)) ** 2 * theta / 2
    assert dist.tsss(x, y) == pytest.approx(triangle * sector)


def _tsss_reference(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)
    cos = np.clip(x @ y / (norm_x * norm_y), -1.0, 1.0)
    theta = np.arccos(cos) + np.radians(10)
    triangle = norm_x * norm_y * np.sin(theta) / 2
    sector = (np.linalg.norm(x - y) + abs(norm_x - norm_y)) ** 2 * theta / 2
    return triangle * sector


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tsss_identical_and_parallel_vectors(dtype):
    # The cosine of parallel vectors can exceed 1 by one rounding step, and
    # arccos of such a value is NaN.
    X = np.random.default_rng(0).normal(size=(2000, 8)).astype(dtype)
    self_dists = np.array([dist.tsss(x, x) for x in X])
    assert np.all(self_dists == 0.0)
    x = X[2]
    for factor in (dtype(1.0000001), dtype(2.0)):
        y = x * factor
        assert np.isfinite(dist.tsss(x, y))
        assert dist.tsss(x, y) == pytest.approx(_tsss_reference(x, y), rel=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tsss_antiparallel_vectors(dtype):
    # The cosine of antiparallel vectors can fall below -1 by one rounding
    # step.
    X = np.random.default_rng(0).normal(size=(2000, 8)).astype(dtype)
    assert np.all(np.isfinite([dist.tsss(x, -x) for x in X]))
    x = X[2]
    assert dist.tsss(x, -x) == pytest.approx(_tsss_reference(x, -x), rel=1e-4)


def test_tsss_query_returns_training_points_first():
    X = np.random.default_rng(0).normal(size=(300, 8)).astype(np.float32)
    index = NNDescent(X, metric="tsss", n_neighbors=10, random_state=0, n_jobs=1)
    indices, distances = index.query(X, k=1, epsilon=0.3)
    assert np.all(np.isfinite(distances))
    assert_array_equal(indices[:, 0], np.arange(300))


def test_sparse_correlation_with_zero_centred_shared_entry():
    # Index 1 is stored in both rows and x[1] equals mean(x), so its centred
    # product is exactly zero; it must still be treated as a shared index.
    x = np.array([3.0, 1.0, 0.0, 0.0], dtype=np.float32)
    y = np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32)
    sx = csr_matrix(x[None, :])
    sy = csr_matrix(y[None, :])
    result = spdist.sparse_correlation(
        sx.indices, sx.data, sy.indices, sy.data, x.shape[0]
    )
    expected = pairwise_distances(x[None, :], y[None, :], metric="correlation")[0, 0]
    assert_array_almost_equal(result, expected, decimal=6)


@pytest.mark.parametrize("empty_first", [True, False])
def test_sparse_dot_product_with_empty_vector(empty_first):
    # Empty vectors are usually slices of larger arrays (an empty CSR row, or
    # an empty search-tree hyperplane), so the memory just past them holds
    # real indices and values that must not be read.
    full_inds = np.array([5], dtype=np.int32)
    full_data = np.array([3.0], dtype=np.float32)
    empty = (full_inds[0:0], full_data[0:0])
    other = (np.array([5], dtype=np.int32), np.array([2.0], dtype=np.float32))
    args = empty + other if empty_first else other + empty

    assert spdist.sparse_dot_product(*args) == 0.0
    assert spdist.sparse_dot(*args) == 1.0


@pytest.mark.parametrize("y", [[0.0, 1.0], [-1.0, 1.0]])
def test_proxy_inner_product_without_positive_inner_product(y):
    # orthogonal or opposed vectors are maximally distant, as in
    # alternative_inner_product, instead of dividing by sqrt(0)
    x = np.array([1.0, 0.0], dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    assert dist.proxy_inner_product(x, y) == dist.FLOAT32_MAX
    assert dist.alternative_inner_product(x, y) == dist.FLOAT32_MAX
    assert dist.proxy_inner_product_query(x, y, np.float32(1.0)) == dist.FLOAT32_MAX


def test_proxy_inner_product_query_orders_by_inner_product():
    rng = np.random.default_rng(0)
    query = rng.normal(size=16).astype(np.float32)
    points = rng.normal(size=(200, 16)) * rng.uniform(0.1, 5.0, size=(200, 1))
    points = np.vstack([points, query[None, :]]).astype(np.float32)
    inv_scale = np.float32(
        1.0 / (np.linalg.norm(query) * np.linalg.norm(points, axis=1).max())
    )
    ips = points @ query
    positive = ips > 0
    dists = np.array(
        [dist.proxy_inner_product_query(query, y, inv_scale) for y in points]
    )

    assert np.all(dists >= 0.0)
    assert np.all(dists[~positive] == dist.FLOAT32_MAX)
    # The best possible point (the query at the largest norm) sits at 0, up to
    # float32 rounding, which differs between platforms
    own_inv_scale = np.float32(1.0 / np.dot(query, query))
    assert dist.proxy_inner_product_query(query, query, own_inv_scale) == pytest.approx(
        0.0, abs=1e-6
    )
    np.testing.assert_array_equal(
        np.argsort(dists[positive], kind="stable"),
        np.argsort(-ips[positive], kind="stable"),
    )


def test_nan_euclidean():
    from sklearn.metrics.pairwise import nan_euclidean_distances

    rng = np.random.default_rng(42)
    data = np.zeros((12, 20), dtype=np.float32)
    data[:10] = rng.standard_normal(size=(10, 20), dtype=np.float32)
    mask = rng.random(data.shape) < 0.25
    data[mask] = np.nan
    # Ensure a pair with zero overlapping present coordinates
    half = data.shape[1] // 2
    rem = data.shape[1] % 2
    data[0] = np.array([1.0, np.nan] * half + ([1.0] if rem else []), dtype=np.float32)
    data[1] = np.array(
        [np.nan, 2.0] * half + ([np.nan] if rem else []), dtype=np.float32
    )

    expected = nan_euclidean_distances(data)
    fn = dist.named_distances["nan_euclidean"]
    got = np.array(
        [
            [fn(data[i], data[j]) for j in range(data.shape[0])]
            for i in range(data.shape[0])
        ]
    )
    assert_array_almost_equal(got, expected, decimal=5)
    assert np.isnan(got[0, 1])
    assert np.isinf(dist.nan_squared_euclidean(data[0], data[1]))
