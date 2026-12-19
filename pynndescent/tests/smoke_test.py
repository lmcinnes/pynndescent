import numpy as np
from sklearn.datasets import make_blobs

from pynndescent import NNDescent
from pynndescent.out_of_core import build_knn_graph


def main():
    data, _ = make_blobs(128, n_features=8, random_state=42)
    index = NNDescent(data, n_neighbors=10, random_state=42)
    ids, distances = index.query(data[:4], k=3)
    assert ids.shape == distances.shape == (4, 3)
    np.testing.assert_array_equal(ids[:, 0], np.arange(4))
    np.testing.assert_allclose(distances[:, 0], 0, atol=1e-5)
    graph, _ = build_knn_graph(
        data, n_neighbors=3, n_clusters=4, spill=2, random_state=42,
        preflight_queries=0, memory_budget_rows=len(data),
    )
    np.testing.assert_array_equal(graph[:, 0], np.arange(len(data)))


if __name__ == "__main__":
    main()

