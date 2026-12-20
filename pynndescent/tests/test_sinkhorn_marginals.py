import numpy as np
import pytest

from pynndescent.distances import sinkhorn
from pynndescent.optimal_transport import (
    make_fixed_cost_sinkhorn_distance,
    sinkhorn_distance,
    sinkhorn_transport_plan,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale_x,scale_y", [(1.0, 1.0), (3.0, 7.0)])
@pytest.mark.parametrize("zero_bins", [False, True])
def test_sinkhorn_normalized_marginals(dtype, scale_x, scale_y, zero_bins):
    # Equal marginals and symmetric costs admit an analytic transport plan.
    regularization = 0.5
    expected = 2.0 / (1.0 + np.exp(2.0 / regularization))
    if zero_bins:
        x = np.array([0.0, 0.5, 0.0, 0.5], dtype=dtype)
        y = np.array([0.5, 0.0, 0.5, 0.0], dtype=dtype)
        cost = np.full((4, 4), 9.0, dtype=dtype)
        cost[np.ix_([1, 3], [0, 2])] = [[0.0, 2.0], [2.0, 0.0]]
    else:
        x = np.array([0.5, 0.5], dtype=dtype)
        y = x.copy()
        cost = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=dtype)
    x *= scale_x
    y *= scale_y
    originals = [a.copy() for a in (x, y, cost)]
    assert sinkhorn(x, y, cost, regularization) == pytest.approx(expected, rel=1e-6)
    for actual, original in zip((x, y, cost), originals):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sinkhorn_single_nonzero_bin_uses_masked_cost(dtype):
    x = np.array([0.0, 0.0, 4.0], dtype=dtype)
    y = np.array([0.0, 7.0, 0.0, 0.0], dtype=dtype)
    cost = np.arange(12, dtype=dtype).reshape(3, 4)
    assert sinkhorn(x, y, cost, 2.0) == pytest.approx(9.0)


@pytest.mark.parametrize("mass", [0.9, 0.51])
@pytest.mark.parametrize("metric", [sinkhorn, sinkhorn_distance])
def test_sinkhorn_reports_unstable_scaling(metric, mass):
    x = np.array([mass, 1.0 - mass])
    y = x[::-1].copy()
    cost = np.array([[0.0, 1000.0], [1000.0, 0.0]])

    with pytest.raises(ValueError, match="Increase regularization"):
        metric(x, y, cost, 0.1)

    assert metric(x, x, cost, 0.1) == pytest.approx(0.0)


def test_fixed_cost_sinkhorn_reports_unreachable_marginals():
    x = np.array([0.51, 0.49])
    y = x[::-1].copy()
    cost = np.array([[0.0, 1000.0], [1000.0, 0.0]])
    metric = make_fixed_cost_sinkhorn_distance(cost, 0.1)
    with pytest.raises(ValueError, match="Increase regularization"):
        metric(x, y)
    assert metric(x, x) == pytest.approx(0.0)


def test_sinkhorn_accepts_feasible_marginals_after_kernel_underflow():
    x = np.array([0.4, 0.3, 0.3])
    y = np.array([0.2, 0.5, 0.3])
    cost = np.array([[0.0, 0.2, 1000.0], [0.2, 0.0, 1000.0], [1000.0, 1000.0, 0.0]])

    expected = sinkhorn(x, y, np.minimum(cost, 40.0), 0.1)
    assert sinkhorn(x, y, cost, 0.1) == pytest.approx(expected)


def test_sinkhorn_accepts_feasible_kernel_at_a_saturated_edge():
    x = np.array([0.5, 0.5])
    cost = np.array([[0.0, 1000.0], [1.0, 0.0]])

    result = sinkhorn(x, x, cost, 0.1)

    assert 0.0 <= result < 1e-4


def test_sinkhorn_reports_an_infeasible_group_of_kernel_rows():
    x = np.array([0.3, 0.3, 0.4])
    y = np.array([0.5, 0.25, 0.25])
    cost = np.array([[0.0, 1000.0, 1000.0], [0.0, 1000.0, 1000.0], [0.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="Increase regularization"):
        sinkhorn(x, y, cost, 0.1)


def test_sinkhorn_transport_plan_honors_an_explicit_iteration_limit():
    x = np.array([0.51, 0.49])
    y = x[::-1].copy()
    cost = np.array([[0.0, 1000.0], [1000.0, 0.0]])

    plan = sinkhorn_transport_plan(x, y, cost, 0.1, max_iter=1)

    np.testing.assert_allclose(plan, np.diag(x))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sinkhorn_index_with_zero_bins(dtype):
    from pynndescent import NNDescent

    # Point masses have a unique transport plan regardless of regularization.
    data = np.eye(4, dtype=dtype) * np.arange(1, 5, dtype=dtype)[:, None]
    cost = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]).astype(dtype)
    index = NNDescent(
        data,
        metric="sinkhorn",
        metric_kwds={"cost": cost},
        n_neighbors=4,
        random_state=42,
        n_jobs=1,
    )
    indices, distances = index.neighbor_graph
    for row in range(len(data)):
        np.testing.assert_array_equal(np.sort(indices[row]), np.arange(4))
        np.testing.assert_allclose(distances[row], cost[row, indices[row]], atol=1e-6)


def test_sinkhorn_from_workqueue_parallel_region(tmp_path):
    # A subprocess isolates Numba's once-per-process threading-layer selection
    # and turns a nested-workqueue abort into a test failure, not a suite abort.
    import os
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import numba
        import numpy as np
        from pynndescent.distances import sinkhorn

        @numba.njit(parallel=True)
        def distances(x, y, cost):
            result = np.empty(4)
            for i in numba.prange(4):
                result[i] = sinkhorn(x[i], y, cost, 0.5)
            return result

        x = np.array([0.0, 0.5, 0.0, 0.5])[None, :] * np.arange(1, 5)[:, None]
        y = np.array([0.5, 0.0, 0.5, 0.0])
        cost = np.full((4, 4), 9.0)
        cost[np.ix_([1, 3], [0, 2])] = [[0.0, 2.0], [2.0, 0.0]]
        expected = 2.0 / (1.0 + np.exp(4.0))
        np.testing.assert_allclose(distances(x, y, cost), expected, rtol=1e-6)
        assert numba.threading_layer() == "workqueue"
        """)
    env = dict(
        os.environ,
        NUMBA_THREADING_LAYER="workqueue",
        NUMBA_NUM_THREADS="2",
        NUMBA_CACHE_DIR=str(tmp_path),
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
