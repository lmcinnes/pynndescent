import os

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from pynndescent import NNDescent
from pynndescent.coarse import (
    assign_top_s,
    balance_offsets,
    certify,
    emeans,
    power_values,
)
from pynndescent.out_of_core import (
    _SampleRows,
    BlockStore,
    _merge_sources,
    _Source,
    build_knn_graph,
)


@pytest.fixture(scope="module")
def blobs():
    X, _ = make_blobs(
        12000, n_features=16, centers=30, cluster_std=3.0, random_state=42
    )
    return X.astype(np.float32)


def exact_knn(X, rows, k):
    d2 = power_values(X[rows], X)
    d2[np.arange(rows.shape[0]), rows] = np.inf
    order = np.argsort(d2, axis=1)[:, :k]
    return order, np.take_along_axis(d2, order, axis=1)


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)])


@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_emeans_matches_lloyd(init):
    # Unstructured anisotropic data: few local minima, so held-out loss compares
    # the optimisers rather than the luck of the initialisation.
    rng = np.random.RandomState(0)
    X = (rng.standard_normal((12000, 16)) * np.linspace(0.5, 3, 16)).astype(np.float32)
    train, test = X[:9000], X[9000:]
    c = emeans(train, 32, n_epochs=3, init=init, random_state=0)
    lloyd = KMeans(32, init="random", n_init=1, max_iter=25, random_state=0).fit(train)
    mse_e = power_values(test, c).min(axis=1).mean()
    mse_l = power_values(test, lloyd.cluster_centers_.astype(np.float32)).min(axis=1).mean()
    assert c.shape == (32, 16)
    assert mse_e <= 1.02 * mse_l


def test_emeans_without_revival(blobs):
    c = emeans(blobs, 16, revival="none", random_state=1)
    assert np.all(np.isfinite(c))


def test_emeans_includes_partial_batch():
    data = np.arange(11, dtype=np.float32)[:, None]
    centers = emeans(data, 1, batch_size=5, n_epochs=1, random_state=0)
    np.testing.assert_allclose(centers, [[5.0]])


def test_emeans_chunked_source_matches_in_memory(blobs, tmp_path):
    # Reading the sample in chunks from disk replays exactly the same batches.
    path = str(tmp_path / "x.npy")
    np.save(path, blobs)
    ids = np.sort(np.random.RandomState(3).choice(blobs.shape[0], 4000, replace=False))
    expected = emeans(blobs[ids], 16, random_state=1)
    got = emeans(_SampleRows(BlockStore(path, block_size=999), ids), 16,
                 chunk_rows=700, random_state=1)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("spill", [1, 2, 3, 7])
def test_balance_counts_match_ranked_assignments(spill):
    from pynndescent.coarse import _top_s_counts

    rng = np.random.default_rng(10)
    # Deliberate ties, uneven work partitions and nonzero offsets.
    values = rng.integers(0, 5, size=(103, 7)).astype(np.float32)
    offsets = np.array([0, 1, 0, 2, 1, 0, 1], dtype=np.float32)
    ranked = np.argsort(values + offsets, axis=1, kind="stable")[:, :spill]
    expected = np.bincount(ranked.ravel(), minlength=7)
    np.testing.assert_array_equal(_top_s_counts(values, offsets, spill, 3), expected)


def test_balance_offsets_respects_cap(blobs):
    rng = np.random.RandomState(0)
    order = rng.permutation(blobs.shape[0])
    fit, fresh = blobs[order[:6000]], blobs[order[6000:]]
    c = emeans(fit, 16, random_state=0)
    spill, cap = 3, 0.25
    unbalanced, _ = assign_top_s(fresh, c, spill)
    assert np.bincount(unbalanced.ravel(), minlength=16).max() / fresh.shape[0] > cap
    lam, share = balance_offsets(fit, c, spill, cap)
    assert np.all(lam >= 0)
    assert share <= cap + 1e-6
    labels, _ = assign_top_s(fresh, c, spill, lam)
    fresh_share = np.bincount(labels.ravel(), minlength=16).max() / fresh.shape[0]
    assert fresh_share <= cap * 1.1
    # every row gets distinct clusters
    assert np.all(labels[:, 0] != labels[:, 1])


def test_merge_matches_naive_union(tmp_path):
    rng = np.random.RandomState(0)
    n, k = 500, 6
    sources, cands = [], [dict() for _ in range(n)]
    for s in range(3):
        ids = np.sort(rng.choice(n, 300, replace=False)).astype(np.int64)
        idx = rng.randint(0, n, size=(300, k)).astype(np.int32)
        # a pair's distance must not depend on the source, as in real graphs
        dist = (((ids[:, None] * 7919 + idx * 104729) % 1000) / 1000.0).astype(
            np.float32
        )
        idx[:, -1] = -1
        for r, i in enumerate(ids):
            for j, dd in zip(idx[r], dist[r]):
                if j >= 0:
                    cands[i][j] = min(cands[i].get(j, np.inf), dd)
        base = str(tmp_path / f"s{s}")
        np.save(base + ".ids.npy", ids)
        np.save(base + ".idx.npy", idx)
        np.save(base + ".dist.npy", dist)
        sources.append(_Source(base + ".ids.npy", base + ".idx.npy", base + ".dist.npy"))
    out_i = np.lib.format.open_memmap(str(tmp_path / "i.npy"), "w+", np.int32, (n, k))
    out_d = np.lib.format.open_memmap(str(tmp_path / "d.npy"), "w+", np.float32, (n, k))
    _merge_sources(sources, n, k, out_i, out_d, range_rows=128)
    for i in range(n):
        expect = sorted(cands[i].items(), key=lambda t: t[1])[:k]
        got = [(j, d) for j, d in zip(out_i[i], out_d[i]) if j >= 0]
        assert len(set(j for j, _ in got)) == len(got)
        assert [j for j, _ in got] == [j for j, _ in expect] or np.allclose(
            [d for _, d in got], [d for _, d in expect]
        )


def test_end_to_end_recall_and_conventions(blobs, tmp_path):
    k = 10
    idx, dist, rep = build_knn_graph(
        blobs,
        n_neighbors=k,
        memory_budget_rows=3000,
        spill=3,
        work_dir=str(tmp_path / "wd"),
        random_state=0,
        return_report=True,
    )
    assert idx.shape == (blobs.shape[0], k) and dist.shape == idx.shape
    assert rep["cluster_size_max"] <= 3000
    assert rep["coassignment_ceiling"] > 0.9
    # self first, no duplicates or other self entries
    assert np.all(idx[:, 0] == np.arange(blobs.shape[0]))
    assert np.all(dist[:, 0] == 0)
    assert not np.any(idx[:, 1:] == np.arange(blobs.shape[0])[:, None])
    assert all(len(set(r)) == k for r in idx[:200])
    # distances are euclidean and sorted
    rows = np.arange(0, blobs.shape[0], 97)
    true_d = np.sqrt(((blobs[rows, None, :] - blobs[idx[rows]]) ** 2).sum(-1))
    np.testing.assert_allclose(dist[rows], true_d, rtol=1e-3, atol=1e-3)
    assert np.all(np.diff(dist[rows], axis=1) >= -1e-5)

    truth, _ = exact_knn(blobs, rows, k - 1)
    ooc = recall(idx[rows, 1:], truth)
    ii, _ = NNDescent(blobs, n_neighbors=k, random_state=0).neighbor_graph
    mem = recall(ii[rows, 1:], truth)
    assert ooc >= 0.97 * mem


def test_cosine_and_inputs(blobs, tmp_path):
    k = 8
    X = blobs + 20.0  # keep away from the origin so cosine is meaningful
    a, b = str(tmp_path / "a.npy"), str(tmp_path / "b.npy")
    np.save(a, X[:5000])
    np.save(b, X[5000:])
    kw = dict(n_neighbors=k, metric="cosine", n_clusters=8, spill=2, random_state=3)
    i1, d1 = build_knn_graph(X, **kw)
    i2, d2 = build_knn_graph([a, b], **kw)
    np.testing.assert_array_equal(i1, i2)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    rows = np.arange(0, X.shape[0], 113)
    cos_d = 1.0 - np.einsum("rd,rkd->rk", Xn[rows], Xn[i1[rows]])
    np.testing.assert_allclose(d1[rows], cos_d, atol=1e-4)


def test_leader_shards_rerank_before_truncating():
    from pynndescent.out_of_core import _cluster_graph

    # All distinct pairs tie in the leader index (dot product <= 0). Any four
    # candidates include at most one antipode, so the best two are orthogonal.
    axes = np.eye(3, dtype=np.float32)
    data = np.vstack([axes, -axes])
    ids = np.arange(len(data), dtype=np.int64)
    options = {"tree_init": "leaders", "n_iters": 0}
    found, scores = _cluster_graph(ids, data, 0, 2, 4, 42, 1, 0, options, "cosine")
    assert (found >= 0).all()
    assert (found[:, 0] != found[:, 1]).all()
    np.testing.assert_array_equal(scores, 2.0)
    np.testing.assert_array_equal((data[:, None] * data[found]).sum(axis=2), 0.0)


def test_leader_shards_preserve_distances_and_resume_guard(tmp_path, monkeypatch):
    from pynndescent import leader_init
    from pynndescent.out_of_core import _cluster_graph

    rng = np.random.default_rng(901)
    data = rng.normal(size=(1800, 40)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    options = {"tree_init": "leaders", "max_candidates": 16}
    # Arbitrary global IDs exercise translation after scoring local neighbours.
    ids = 2 * np.arange(len(data), dtype=np.int64)
    found, scores = _cluster_graph(ids, data, 1, 7, 14, 42, 2, 0, options, "cosine")
    assert (found % 2 == 0).all()
    monkeypatch.setattr(leader_init, "MIN_SHARD_ROWS", 500)
    auto_idx, auto_dist = _cluster_graph(
        ids, data, 1, 7, 14, 42, 2, 0, {"max_candidates": 16}, "cosine"
    )
    np.testing.assert_array_equal(auto_idx, found)
    np.testing.assert_array_equal(auto_dist, scores)
    expected = ((data[:, None] - data[found // 2]) ** 2).sum(axis=2)
    np.testing.assert_allclose(scores, expected, atol=2e-6)
    kw = dict(metric="cosine", n_neighbors=7, n_clusters=5, spill=2,
              work_dir=str(tmp_path / "leaders"), include_self=False, n_jobs=2,
              brute_force_threshold=0, preflight_queries=0, random_state=42)
    ii, dd = build_knn_graph(data, nndescent_kwds=options, **kw)
    np.testing.assert_allclose(dd, 1 - np.einsum("ij,ikj->ik", data, data[ii]), atol=2e-6)
    assert (np.diff(dd, axis=1) >= 0).all()
    with pytest.raises(ValueError, match="different settings"):
        build_knn_graph(data, nndescent_kwds={"tree_init": True}, **kw)


def test_resume_and_config_guard(blobs, tmp_path):
    wd = str(tmp_path / "wd")
    kw = dict(n_neighbors=8, n_clusters=8, spill=2, random_state=5, work_dir=wd)
    i1, d1 = build_knn_graph(blobs, **kw)
    i1, d1 = np.array(i1), np.array(d1)
    # interrupt: forget the merge and one cluster build
    os.remove(os.path.join(wd, "phase4.done"))
    os.remove(os.path.join(wd, "phase3.done"))
    os.remove(os.path.join(wd, "graphs", "c00000.done"))
    i2, d2 = build_knn_graph(blobs, **kw)
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_allclose(d1, d2)
    with pytest.raises(ValueError, match="different settings"):
        build_knn_graph(blobs, **dict(kw, spill=3))


def test_checked_resume_skips_rebuilding_completed_graph(blobs, tmp_path, monkeypatch):
    from pynndescent.out_of_core import _WorkDir

    data = blobs[:200].copy()
    kw = dict(n_neighbors=5, n_clusters=4, spill=2, random_state=5,
              metric="cosine", work_dir=tmp_path, return_report=True)
    ids, distances, report = build_knn_graph(data, **kw)
    expected = ids.copy(), distances.copy()
    del ids, distances

    def unexpected(*args, **kwargs):
        pytest.fail("completed builds should not reprocess the rows or rewrite metadata")

    with monkeypatch.context() as patch:
        patch.setattr(BlockStore, "_finish", unexpected)
        patch.setattr(_WorkDir, "write_json", unexpected)
        shards = [np.asfortranarray(data[:50]), data[50:]]
        ids, distances, again = build_knn_graph(shards, block_size=37, **kw)
        np.testing.assert_array_equal(ids, expected[0])
        np.testing.assert_array_equal(distances, expected[1])
        assert again == report
        del ids, distances
    # Check the original input even when a rescaled row normalizes identically.
    changed = data.copy()
    changed[-1] *= 2
    with pytest.raises(ValueError, match="different settings or data"):
        build_knn_graph(changed, **kw)
    changed[-1] = 0
    with pytest.raises(ValueError, match="nonzero"):
        build_knn_graph(changed, overwrite=True, **kw)
    assert (tmp_path / "final.done").is_file()
    ids, _, _ = build_knn_graph(data, include_self=False, **kw)
    assert not (ids == np.arange(len(ids))[:, None]).any()


def test_certified_rows_are_exact(blobs, tmp_path):
    """With exact cluster builds, a row whose k-th distance rules out every
    unassigned cluster must have its exact k-NN list."""
    wd = str(tmp_path / "wd")
    k = 6
    build_knn_graph(
        blobs,
        n_neighbors=k,
        n_clusters=16,
        spill=2,
        random_state=0,
        work_dir=wd,
        brute_force_threshold=10**9,
        include_self=False,
    )
    m_idx = np.load(os.path.join(wd, "merged_idx.npy"))
    m_dist = np.load(os.path.join(wd, "merged_dist.npy"))
    labels = np.load(os.path.join(wd, "labels.npy"))
    c = np.load(os.path.join(wd, "centroids.npy"))
    lam = np.load(os.path.join(wd, "offsets.npy"))
    n_bad, _ = certify(blobs, labels, np.sqrt(m_dist[:, -1]), c, lam)
    certified = np.flatnonzero(n_bad == 0)
    assert certified.shape[0] > 0
    rows = certified[:: max(1, certified.shape[0] // 300)]
    _, true_d = exact_knn(blobs, rows, k)
    np.testing.assert_allclose(m_dist[rows], true_d, rtol=1e-4, atol=1e-4)


def test_refinement_does_not_hurt(blobs):
    k = 10
    kw = dict(n_neighbors=k, n_clusters=16, spill=2, random_state=0)
    i0, _ = build_knn_graph(blobs, **kw)
    i1, _, rep = build_knn_graph(blobs, refine_probes=2, return_report=True, **kw)
    rows = np.arange(0, blobs.shape[0], 61)
    truth, _ = exact_knn(blobs, rows, k - 1)
    assert rep["refine_queries"] > 0
    assert recall(i1[rows, 1:], truth) >= recall(i0[rows, 1:], truth) - 1e-9


def test_block_store_take_and_blocks(blobs):
    store = BlockStore([blobs[:1000], blobs[1000:2500]], block_size=700)
    assert store.n_rows == 2500 and store.n_blocks == 4
    got = np.vstack([b for _, b in store.iter_blocks()])
    np.testing.assert_array_equal(got, blobs[:2500])
    ids = np.array([3, 999, 1000, 2499])
    np.testing.assert_array_equal(store.take(ids), blobs[ids])


def test_invalid_arguments(blobs):
    with pytest.raises(ValueError):
        build_knn_graph(blobs, metric="manhattan", n_clusters=8)
    with pytest.raises(ValueError):
        build_knn_graph(blobs)
    with pytest.raises(ValueError):
        build_knn_graph(blobs, n_clusters=4, spill=4)


@pytest.mark.parametrize("option", [
    "memory_budget_rows", "n_neighbors", "block_size", "merge_range_rows",
    "sample_size", "emeans_epochs", "spill",
])
def test_reject_zero_sizes(blobs, option):
    with pytest.raises(ValueError, match=option):
        build_knn_graph(blobs[:100], **{option: 0})


def test_invalid_coarse_kernel_inputs(blobs):
    from pynndescent.out_of_core_query import merge_probes

    x, centers = blobs[:10], blobs[10:12]
    with pytest.raises(ValueError, match="spill"):
        assign_top_s(x, centers, 3)
    labels, _ = assign_top_s(x, centers, 1)
    with pytest.raises(ValueError, match="max_report"):
        certify(x, labels, np.ones(10), centers, max_report=0)
    with pytest.raises(ValueError, match="kth_dist"):
        certify(x, labels, np.ones(9), centers)
    with pytest.raises(ValueError, match="labels"):
        certify(x, labels + 2, np.ones(10), centers)
    with pytest.raises(ValueError, match="matching"):
        merge_probes(labels[:, None, :], np.ones((1, 1, 1)), 2)
    with pytest.raises(ValueError, match="k must"):
        merge_probes(labels[:, None, :], np.ones((10, 1, 1)), 0)
    idx, dist = merge_probes(labels[:, None, :], np.full((10, 1, 1), 9.0), 1, "l2")
    np.testing.assert_array_equal(idx, labels)
    np.testing.assert_allclose(dist, 3.0)


def test_empty_shards_and_default_seed_resume(tmp_path):
    # Tied assignments can leave entire clusters empty.
    data = np.ones((30, 4), dtype=np.float32)
    kw = dict(n_neighbors=3, n_clusters=4, spill=1, memory_budget_rows=40,
              preflight_queries=0, work_dir=tmp_path)
    ids, dist = build_knn_graph(data, **kw)
    assert np.isfinite(np.load(tmp_path / "centroids.npy")).all()
    assert (ids >= 0).all()
    assert (dist == 0).all()
    again, distances = build_knn_graph(data, block_size=8, **kw)
    np.testing.assert_array_equal(again, ids)
    del ids, dist, again, distances
    changed = data.copy()
    changed[-1, 1] += 1
    with pytest.raises(ValueError, match="different settings or data"):
        build_knn_graph(changed, **kw)
    for extra in ({"cap_headroom": 0.05}, {"nndescent_kwds": {"n_iters": 1}}):
        with pytest.raises(ValueError, match="different settings"):
            build_knn_graph(data, **kw, **extra)
    for extra in ({"random_state": -1}, {"random_state": 2**32}, {"spill_tau": 1}):
        with pytest.raises(ValueError, match=next(iter(extra))):
            build_knn_graph(data, overwrite=True, **kw, **extra)
        assert (tmp_path / "final.done").is_file()
    other = [tmp_path / "notes.txt", tmp_path / "graphs" / "user.txt"]
    for path in other:
        path.write_text("keep")
    build_knn_graph(changed, overwrite=True, random_state=2**32 - 1, **kw)
    assert all(path.read_text() == "keep" for path in other)


def test_overwrite_refuses_unrelated_directory(tmp_path, blobs):
    config = tmp_path / "config.json"
    config.write_text("{}")
    with pytest.raises(ValueError, match="work_dir"):
        build_knn_graph(blobs[:60], n_clusters=4, work_dir=tmp_path, overwrite=True)
    assert config.read_text() == "{}"
    assert list(tmp_path.iterdir()) == [config]


@pytest.mark.parametrize("name", ["", ".", "..", "../other", "/tmp/index", "a/b",
                                  r"a\b", "C:drive", "rows_rcm", "rows_cluster"])
def test_global_index_name_is_local(tmp_path, name):
    from pynndescent.out_of_core_query import GlobalIndex, prepare_global

    (tmp_path / "final.done").touch()
    with pytest.raises(ValueError, match="name"):
        prepare_global(tmp_path, name=name)
    with pytest.raises(ValueError, match="name"):
        GlobalIndex(tmp_path, name=name)
    assert not (tmp_path / "global").exists()


def test_global_squared_distances_and_seed(tmp_path, blobs):
    from pynndescent.out_of_core_query import GlobalIndex, prepare_global, query_partitions

    # Seed 1 gives a negative first draw in the signed NNDescent RNG state.
    data, queries = blobs[:200], blobs[200:205]
    kw = dict(n_clusters=4, spill=2, n_neighbors=5, random_state=1,
              preflight_queries=0, metric="sqeuclidean", work_dir=tmp_path)
    build_knn_graph(data, **kw)
    prepare_global(tmp_path)
    index = GlobalIndex(tmp_path)
    idx, dist = index.query(queries, k=3)
    assert (idx >= 0).all()
    expected = ((data[idx] - queries[:, None, :]) ** 2).sum(axis=-1)
    np.testing.assert_allclose(dist, expected, rtol=1e-5)
    with pytest.raises(ValueError, match="n_probes"):
        query_partitions(tmp_path, queries, k=3, n_probes=0)
    with pytest.raises(ValueError, match="finite"):
        index.query(np.full_like(queries, np.nan), k=3)
    del index
    build_knn_graph(data, **kw, refine_probes=1)
    with pytest.raises(ValueError, match="prepare_global"):
        GlobalIndex(tmp_path)
    prepare_global(tmp_path)
    build_knn_graph(data, **kw, refine_probes=2)
    with pytest.raises(ValueError, match="prepare_global"):
        GlobalIndex(tmp_path)
    prepare_global(tmp_path)
    build_knn_graph(data, **kw, overwrite=True)
    with pytest.raises(ValueError, match="prepare_global"):
        GlobalIndex(tmp_path)


def test_invalid_out_of_core_rows(blobs):
    data = blobs[:100].copy()
    data[0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        build_knn_graph(data, n_clusters=4, metric="cosine")
    data[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_knn_graph(data, n_clusters=4)


def test_block_store_pickles_paths_not_data(blobs, tmp_path):
    import pickle

    path = str(tmp_path / "x.npy")
    np.save(path, blobs)
    store = BlockStore(path, block_size=1000, normalize=True)
    payload = pickle.dumps(store)
    assert len(payload) < 10_000
    clone = pickle.loads(payload)
    np.testing.assert_array_equal(clone.read_block(3)[1], store.read_block(3)[1])


def test_wider_cluster_builds(blobs):
    kw = dict(n_neighbors=8, n_clusters=8, spill=2, random_state=0,
              brute_force_threshold=0)
    i0, d0 = build_knn_graph(blobs, build_width=8, **kw)
    i1, d1 = build_knn_graph(blobs, **kw)  # default: 2 * n_neighbors
    assert i1.shape == i0.shape
    # wider builds should find neighbours at least as close on average
    assert d1[:, -1].mean() <= d0[:, -1].mean() * 1.001


# ---------------------------------------------------------------------------
# dask and Ray inputs
# ---------------------------------------------------------------------------

# Brute-force cluster builds make every path deterministic, so the framework
# backends must reproduce the file-based result exactly.
_EXACT = dict(
    n_neighbors=10, n_clusters=16, spill=3, random_state=1,
    brute_force_threshold=100_000, preflight_queries=200,
)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_dask_matches_local(blobs, metric):
    da = pytest.importorskip("dask.array")
    ref_i, ref_d = build_knn_graph(blobs, metric=metric, **_EXACT)
    # Column chunks are merged; uneven row chunks are fine.
    x = da.from_array(blobs, chunks=(2500, 8))
    idx, dist, report = build_knn_graph(x, metric=metric, return_report=True, **_EXACT)
    assert isinstance(idx, da.Array) and idx.chunks[0] == x.chunks[0]
    np.testing.assert_array_equal(idx.compute(), ref_i)
    np.testing.assert_allclose(dist.compute(), ref_d, rtol=1e-5, atol=1e-6)
    assert report["framework"] == "dask" and report["n_blocks"] == 5


def test_dask_distributed_nndescent_builds(blobs):
    da = pytest.importorskip("dask.array")
    distributed = pytest.importorskip("distributed")
    rows = np.arange(0, blobs.shape[0], 37)
    truth, _ = exact_knn(blobs, rows, 10)
    kw = dict(n_neighbors=10, n_clusters=8, spill=3, random_state=2,
              brute_force_threshold=0, preflight_queries=0)
    local_i, _ = build_knn_graph(blobs, include_self=False, **kw)
    with distributed.Client(
        n_workers=2, threads_per_worker=2, processes=False, dashboard_address=None
    ):
        idx, _ = build_knn_graph(
            da.from_array(blobs, chunks=3000), include_self=False, **kw
        )
        idx = idx.compute()
    assert recall(idx[rows], truth) >= 0.98 * recall(local_i[rows], truth)


def test_ray_matches_local(blobs):
    ray = pytest.importorskip("ray")
    pytest.importorskip("ray.data")
    ref_i, ref_d = build_knn_graph(blobs, **_EXACT)
    started = not ray.is_initialized()
    if started:
        ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        refs = [ray.put(blobs[a : a + 2500]) for a in range(0, blobs.shape[0], 2500)]
        ri, rd = build_knn_graph(refs, **_EXACT)
        assert len(ri) == len(refs)
        np.testing.assert_array_equal(np.concatenate(ray.get(ri)), ref_i)
        np.testing.assert_allclose(np.concatenate(ray.get(rd)), ref_d, rtol=1e-5, atol=1e-6)

        ds = ray.data.from_numpy(blobs).repartition(3)
        ri, _ = build_knn_graph(ds, **_EXACT)
        np.testing.assert_array_equal(np.concatenate(ray.get(ri)), ref_i)

        with pytest.raises(ValueError, match="work_dir"):
            build_knn_graph(refs, work_dir="unused", **_EXACT)
    finally:
        if started:
            ray.shutdown()


def test_query_partitions(blobs, tmp_path):
    from pynndescent.out_of_core_query import merge_probes, query_partitions

    data, queries = blobs[:-300], blobs[-300:]
    truth = np.argsort(power_values(queries, data), axis=1)[:, :10]
    wd = str(tmp_path / "wd")
    build_knn_graph(data, n_neighbors=15, n_clusters=16, spill=3, random_state=0,
                    work_dir=wd)
    idx, dist, (pi, pd) = query_partitions(
        wd, queries, k=10, n_probes=6, return_probe_results=True
    )
    assert idx.shape == (300, 10) and dist.shape == (300, 10)
    assert all(len(set(r[r >= 0])) == (r >= 0).sum() for r in idx)  # no duplicates
    assert np.all(np.diff(dist, axis=1) >= -1e-6)
    recalls = [recall(merge_probes(pi, pd, 10, n_probes=m)[0], truth) for m in (1, 3, 6)]
    assert recalls[0] <= recalls[1] <= recalls[2] and recalls[2] >= 0.95
    # Merging all probes reproduces the returned result.
    np.testing.assert_array_equal(merge_probes(pi, pd, 10)[0], idx)
    with pytest.raises(ValueError, match="k must be"):
        query_partitions(wd, queries, k=20)

    # Saved indexes give the same answers as indexes prepared on the fly.
    from pynndescent.out_of_core_query import prepare_partitions

    prepare_partitions(wd)
    idx2, dist2 = query_partitions(wd, queries, k=10, n_probes=6)
    np.testing.assert_array_equal(idx2, idx)
    np.testing.assert_allclose(dist2, dist, rtol=1e-5)
    # Memory-mapped rows (few queries per cluster) give the same answers too.
    idx3, _ = query_partitions(wd, queries, k=10, n_probes=6, read_rows_from=10**9)
    np.testing.assert_array_equal(idx3, idx)
    prepare_partitions(wd)  # already done: a no-op

    # Query-at-a-time search of the partition gives the batch's answers.
    from pynndescent.out_of_core_query import PartitionIndex

    idx4, dist4 = PartitionIndex(wd).query(queries, k=10, n_probes=6)
    np.testing.assert_array_equal(idx4, idx)
    np.testing.assert_allclose(dist4, dist, rtol=1e-5)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_global_index(blobs, tmp_path, metric):
    from pynndescent.out_of_core_query import GlobalIndex, prepare_global

    data, queries = blobs[:-300], blobs[-300:]
    if metric == "cosine":
        unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
        truth = np.argsort(-unit(queries) @ unit(data).T, axis=1)[:, :10]
    else:
        truth = np.argsort(power_values(queries, data), axis=1)[:, :10]
    wd = str(tmp_path / "wd")
    build_knn_graph(data, n_neighbors=15, n_clusters=16, spill=3, metric=metric,
                    random_state=0, work_dir=wd)
    prepare_global(wd)
    index = GlobalIndex(wd)
    idx, dist = index.query(queries, k=10, epsilon=0.2)
    assert idx.shape == (300, 10) and idx.dtype == np.int64
    # As good as an in-memory index over a graph of the same width.
    ref = NNDescent(data, metric=metric, n_neighbors=15, random_state=0)
    ref_idx, ref_dist = ref.query(queries, k=10, epsilon=0.2)
    assert recall(idx, truth) >= recall(ref_idx, truth) - 0.02
    # Distances are in the build's metric.
    both = idx[:, 0] == ref_idx[:, 0]
    np.testing.assert_allclose(dist[both, 0], ref_dist[both, 0], rtol=1e-4, atol=1e-6)
    # Single queries (serial search) give the batch's answers.
    single = GlobalIndex(wd, parallel_batch_queries=False)
    np.testing.assert_array_equal(
        np.vstack([single.query(q, k=10, epsilon=0.2)[0] for q in queries[:50]]), idx[:50]
    )
    stamp = os.path.getmtime(os.path.join(wd, "global", "index", "state.pkl"))
    prepare_global(wd)  # already done: a no-op
    assert os.path.getmtime(os.path.join(wd, "global", "index", "state.pkl")) == stamp

    # Rows are grouped by first cluster; the index is saved as files.
    order = np.load(os.path.join(wd, "global", "order_rcm.npy"))
    np.testing.assert_array_equal(np.sort(order), np.arange(data.shape[0]))
    labels = np.load(os.path.join(wd, "labels.npy"))[:, 0]
    assert np.all(np.diff(labels[order]) >= 0)
    assert index.placement == {
        "trees": "memory", "graph_indptr": "memory", "graph_indices": "memory",
        "vertex_order": "memory", "rows": "mapped",
    }
    # Whatever the budget puts in memory, the answers are the same.
    for budget, rows_place, graph_place in (
        (0, "mapped", "mapped"), (10**12, "memory", "memory")
    ):
        other = GlobalIndex(wd, memory_budget=budget)
        assert other.placement["rows"] == rows_place
        assert other.placement["graph_indices"] == graph_place
        np.testing.assert_array_equal(other.query(queries, k=10, epsilon=0.2)[0], idx)
    assert GlobalIndex(wd, memory_budget=0).memory_bytes < index.memory_bytes
    # Read-ahead hints for what is memory-mapped change nothing but speed; with
    # "auto" they stay off while it is all cached, as these small files are.
    assert index.prefetching == {"rows": False}
    for prefetch in (True, False, "auto"):
        other = GlobalIndex(wd, memory_budget=0, prefetch=prefetch, prefetch_check=100)
        assert set(other.prefetching) == {"rows", "graph_indices"}
        assert all(on == (prefetch is True) for on in other.prefetching.values())
        np.testing.assert_array_equal(other.query(queries, k=10, epsilon=0.2)[0], idx)
    single_hinted = GlobalIndex(
        wd, memory_budget=0, prefetch=True, parallel_batch_queries=False
    )
    np.testing.assert_array_equal(
        np.vstack([single_hinted.query(q, k=10, epsilon=0.2)[0] for q in queries[:50]]),
        idx[:50],
    )
    with pytest.raises(ValueError, match="prefetch"):
        GlobalIndex(wd, prefetch="always")
    # Expanding several frontier vertices together changes the walk but finds
    # at least as much, and does not depend on read-ahead or batching.
    for budget in (None, 0):
        wide = GlobalIndex(wd, memory_budget=budget, beam_width=4, prefetch=True)
        assert wide.index._search_function.hints[3] == 4
        w_idx, w_dist = wide.query(queries, k=10, epsilon=0.2)
        assert recall(w_idx, truth) >= recall(idx, truth) - 0.01
        w_single = GlobalIndex(wd, memory_budget=budget, beam_width=4,
                               parallel_batch_queries=False)
        np.testing.assert_array_equal(
            np.vstack([w_single.query(q, k=10, epsilon=0.2)[0] for q in queries[:50]]),
            w_idx[:50],
        )


    # Further indexes on the same rows, searching codes.
    prepare_global(wd, name="sq8", index_kwds={"quantization": "sq8"})
    sq8 = GlobalIndex(wd, name="sq8")
    assert sq8.placement["codes"] == "memory" and sq8.placement["rows"] == "mapped"
    sq_idx, _ = sq8.query(queries, k=10, epsilon=0.2)
    assert recall(sq_idx, truth) >= recall(ref_idx, truth) - 0.03
    sq_wide, _ = GlobalIndex(wd, name="sq8", beam_width=4).query(queries, k=10, epsilon=0.2)
    assert recall(sq_wide, truth) >= recall(sq_idx, truth) - 0.01
    mapped = GlobalIndex(wd, name="sq8", memory_budget=0, prefetch=True)
    assert mapped.placement["codes"] == "mapped"
    assert mapped.prefetching == {"rows": True, "codes": True, "graph_indices": True}
    np.testing.assert_array_equal(mapped.query(queries, k=10, epsilon=0.2)[0], sq_idx)
    # Codes of a projection (lossy on 16 features: compare like with like).
    sq4_kwds = {"quantization": "sq4", "quantization_dims": 8}
    prepare_global(wd, name="sq4", index_kwds=sq4_kwds)
    sq4 = GlobalIndex(wd, name="sq4")
    assert sq4.index._sq_codes.shape[1] % 64 == 0
    sq4_idx, _ = sq4.query(queries, k=10, epsilon=0.2)
    sq4_ref = NNDescent(data, metric=metric, n_neighbors=15, random_state=0, **sq4_kwds)
    sq4_ref_idx, _ = sq4_ref.query(queries, k=10, epsilon=0.2)
    assert recall(sq4_idx, truth) >= recall(sq4_ref_idx, truth) - 0.03
    np.testing.assert_array_equal(
        GlobalIndex(wd, name="sq4", memory_budget=0).query(queries, k=10, epsilon=0.2)[0],
        sq4_idx,
    )
    np.testing.assert_array_equal(index.query(queries, k=10, epsilon=0.2)[0], idx)

    # The default routes each query to its cluster's sample tree; one tree over
    # all rows, or one over a larger sample, are about as good.
    state = index.index
    assert len(state._search_forest) == state._route_centroids.shape[0] <= 16
    assert max(t.indices.shape[0] for t in state._search_forest) < data.shape[0] // 4
    for entry, sample in (("tree", 0.05), ("sample", 0.2)):
        prepare_global(wd, name=entry, entry=entry, entry_sample=sample)
        other = GlobalIndex(wd, name=entry)
        assert getattr(other.index, "_route_centroids", None) is None
        e_idx, _ = other.query(queries, k=10, epsilon=0.2)
        # (Not the default entry, and they vary by platform: about as good.)
        assert recall(e_idx, truth) >= recall(ref_idx, truth) - 0.03

    # Rows in build id order within clusters get their own files, written while
    # indexes over the RCM-ordered rows are loaded (and their rows mapped), and
    # those indexes stay usable.
    prepare_global(wd, name="plain", row_order="cluster")
    order = np.load(os.path.join(wd, "global", "order_cluster.npy"))
    assert np.all(np.diff(order[labels[order] == labels[order][0]]) > 0)
    p_idx, _ = GlobalIndex(wd, name="plain").query(queries, k=10, epsilon=0.2)
    assert recall(p_idx, truth) >= recall(ref_idx, truth) - 0.02
    np.testing.assert_array_equal(GlobalIndex(wd).query(queries, k=10, epsilon=0.2)[0], idx)
    # Rows written for another graph than an index's are refused.
    spec_path = os.path.join(wd, "global", "rows_rcm.spec.json")
    with open(spec_path) as f:
        rows_spec = f.read()
    with open(spec_path, "w") as f:
        f.write(rows_spec.replace('"graph": "', '"graph": "other-'))
    with pytest.raises(ValueError, match="prepare_global"):
        GlobalIndex(wd)
    with open(spec_path, "w") as f:
        f.write(rows_spec)
    with pytest.raises(ValueError, match="row_order"):
        prepare_global(wd, row_order="random")


def test_global_index_prefetch_trials(blobs, tmp_path, monkeypatch):
    """With prefetch="auto", parts not all in memory get a trial of hints on
    and off, and keep the faster; the answers never change."""
    import pynndescent.out_of_core_query as ooq

    data, queries = blobs[:-300], blobs[-300:]
    wd = str(tmp_path / "wd")
    build_knn_graph(data, n_neighbors=15, n_clusters=16, spill=3, random_state=0,
                    work_dir=wd)
    ooq.prepare_global(wd)
    ref, _ = ooq.GlobalIndex(wd).query(queries, k=10, epsilon=0.2)
    monkeypatch.setattr(ooq, "_resident_fraction", lambda array: 0.0)
    index = ooq.GlobalIndex(wd, memory_budget=0, parallel_batch_queries=False,
                            prefetch_check=20, prefetch_trial=6)
    assert set(index._candidates) == {"graph_indices", "rows"}
    seen = []
    out = []
    for q in queries[:60]:
        out.append(index.query(q, k=10, epsilon=0.2)[0])
        seen.append(index._trial is None)
    np.testing.assert_array_equal(np.vstack(out), ref[:60])
    # A trial of 6 queries, then 20 without, then the next trial.
    assert seen[:5] == [False] * 5 and seen[5] and all(seen[5:25]) and not seen[26]
    settled = index.prefetching
    assert settled["rows"] == settled["graph_indices"]
