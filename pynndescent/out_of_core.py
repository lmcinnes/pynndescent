"""Out-of-core k-NN graph construction by partition-with-spill.

The dataset is split into overlapping clusters, each small enough to build an
ordinary in-memory :class:`~pynndescent.NNDescent` graph on, and the per-cluster
graphs are merged into one global k-NN graph:

0. *Pre-flight* (optional): exact k-NN of a few query rows by one streaming
   brute-force pass. Used to report the co-assignment ceiling (the share of true
   neighbour pairs that share a cluster, which bounds recall) and a k-NN radius.
1. *Coarse centroids*: e-means on a random sample (:func:`pynndescent.coarse.emeans`).
2. *Capped spilled assignment*: per-cluster offsets tuned on the sample so that no
   cluster's spilled size exceeds the memory budget, then one streaming pass that
   writes every row to the shard files of its ``spill`` nearest clusters.
3. *Per-cluster builds*: independent NNDescent builds, mapped to global ids.
4. *Merge*: every shard lists its rows in increasing global id, so the per-cluster
   graphs are merged range by range with a k-way merge; no shuffle is needed.
5. *Refinement* (optional, experimental): rows whose current k-th neighbour distance
   reaches a cluster they were not assigned to are queried against that cluster.

Every phase is a sequential streaming pass, a set of independent per-cluster tasks,
or a range-by-range merge, so peak memory is set by the largest cluster rather than
the dataset. Phase outputs live in ``work_dir`` and an interrupted run resumes from
the last completed phase (or cluster, in phase 3).

Supported metrics: euclidean (``"l2"``), ``"sqeuclidean"`` and ``"cosine"`` (rows
are L2-normalised and euclidean distance is used throughout).
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import warnings
from functools import partial
from pathlib import Path

import numba
import numpy as np

from pynndescent.leader_init import resolve_tree_init
from pynndescent.coarse import (
    assign_top_s,
    balance_offsets,
    centroid_distance_matrix,
    certify,
    emeans,
    power_values,
    _row_top_s,
)
from pynndescent.utils import _check_count, checked_heap_push, deheap_sort, make_heap, ts

SUPPORTED_METRICS = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "cosine": "cosine",
}

INT32_MAX = np.iinfo(np.int32).max

# Parameters that change the result; a work directory built with different values
# of these cannot be resumed.
_CONFIG_KEYS = (
    "n_rows",
    "n_features",
    "n_neighbors",
    "metric",
    "n_clusters",
    "spill",
    "cap_rows",
    "cap_headroom",
    "random_state",
    "sample_size",
    "emeans_epochs",
    "revival",
    "spill_tau",
    "preflight_queries",
    "brute_force_threshold",
    "build_width",
    "graph_options",
    "data_digest",
)


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------


def _normalize_rows(X):
    norms = np.sqrt(np.einsum("ij,ij->i", X, X, dtype=np.float64))
    if np.any(norms == 0):
        raise ValueError("Out-of-core cosine distance requires nonzero rows")
    X /= norms[:, None]
    return X


def _check_finite(X):
    if not np.isfinite(X).all():
        raise ValueError("Out-of-core data and queries must contain only finite values")
    return X


class BlockStore:
    """Block-wise, read-only access to the input rows.

    Parameters
    ----------
    data: array-like, path to a ``.npy`` file, or a list of either
        Arrays may be ``np.memmap``; ``.npy`` paths are memory-mapped. A list is
        treated as consecutive row shards with the same number of columns.
    block_size: int
        Rows per block for streaming passes.
    normalize: bool
        L2-normalise rows as they are read (for cosine).
    """

    def __init__(self, data, block_size=65536, normalize=False):
        parts = data if isinstance(data, (list, tuple)) else [data]
        self._spec = (list(parts), block_size, normalize)
        self._parts = []
        for p in parts:
            if isinstance(p, (str, os.PathLike)):
                p = np.load(p, mmap_mode="r")
            if not hasattr(p, "shape") or len(p.shape) != 2:
                raise ValueError("BlockStore inputs must be 2D arrays or .npy paths")
            self._parts.append(p)
        widths = {p.shape[1] for p in self._parts}
        if len(widths) != 1:
            raise ValueError("All input shards must have the same number of columns")
        self.n_features = widths.pop()
        if self.n_features == 0:
            raise ValueError("BlockStore inputs must have at least one feature")
        self._starts = np.concatenate(
            [[0], np.cumsum([p.shape[0] for p in self._parts])]
        ).astype(np.int64)
        self.n_rows = int(self._starts[-1])
        self.block_size = _check_count("block_size", block_size)
        self.normalize = normalize

    def __getstate__(self):
        # Re-open .npy paths in the receiving process rather than pickling the
        # memory maps, which would copy the data.
        return self._spec

    def __setstate__(self, spec):
        self.__init__(spec[0], block_size=spec[1], normalize=spec[2])

    @property
    def n_blocks(self):
        return (self.n_rows + self.block_size - 1) // self.block_size

    def _finish(self, X):
        X = np.array(X, dtype=np.float32, order="C", copy=True)
        _check_finite(X)
        if self.normalize:
            _normalize_rows(X)
        return X

    def _rows(self, start, stop):
        out = []
        p = int(np.searchsorted(self._starts, start, side="right") - 1)
        while start < stop:
            part_stop = min(stop, self._starts[p + 1])
            out.append(self._parts[p][start - self._starts[p] : part_stop - self._starts[p]])
            start = part_stop
            p += 1
        return out[0] if len(out) == 1 else np.vstack(out)

    def read_block(self, i):
        """Return ``(start_row, rows)`` of block ``i`` as float32."""
        if i < 0 or i >= self.n_blocks:
            raise IndexError("block index out of range")
        start = i * self.block_size
        stop = min(start + self.block_size, self.n_rows)
        return start, self._finish(self._rows(start, stop))

    def iter_blocks(self):
        for i in range(self.n_blocks):
            yield self.read_block(i)

    def _input_digest(self, validate):
        """Hash the float32 rows in order, before cosine normalization."""
        digest = hashlib.sha256()
        for start in range(0, self.n_rows, self.block_size):
            stop = min(start + self.block_size, self.n_rows)
            rows = np.ascontiguousarray(self._rows(start, stop), dtype=np.float32)
            if validate:
                _check_finite(rows)
                if self.normalize and not np.all(np.any(rows, axis=1)):
                    raise ValueError("Out-of-core cosine distance requires nonzero rows")
            digest.update(rows)
        return digest.hexdigest()

    def take(self, ids):
        """Rows at increasing global ``ids``, as float32."""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or (ids.size and (ids.min() < 0 or ids.max() >= self.n_rows)):
            raise IndexError("row indices out of range")
        part_of = np.searchsorted(self._starts, ids, side="right") - 1
        out = np.empty((ids.shape[0], self.n_features), dtype=np.float32)
        for p in np.unique(part_of):
            sel = np.flatnonzero(part_of == p)
            out[sel] = self._parts[p][ids[sel] - self._starts[p]]
        _check_finite(out)
        if self.normalize:
            _normalize_rows(out)
        return out


def _framework_of(data):
    """``"dask"`` for a dask array, ``"ray"`` for a Ray Dataset or a list of Ray
    object refs, else None. Neither library is imported unless already loaded."""
    import sys

    if "dask" in sys.modules:
        import dask.array as da

        if isinstance(data, da.Array):
            return "dask"
    if "ray" in sys.modules:
        import ray

        if "ray.data" in sys.modules:
            import ray.data

            if isinstance(data, ray.data.Dataset):
                return "ray"
        if (
            isinstance(data, (list, tuple))
            and len(data) > 0
            and all(isinstance(r, ray.ObjectRef) for r in data)
        ):
            return "ray"
    return None


class _SampleRows:
    """Row source for ``emeans``: rows ``ids[idx]`` of a store, read from disk."""

    def __init__(self, store, ids):
        self.store = store
        self.ids = np.asarray(ids, dtype=np.int64)
        self.shape = (self.ids.shape[0], store.n_features)

    def rows(self, idx):
        gids = self.ids[np.asarray(idx)]
        order = np.argsort(gids, kind="stable")
        out = np.empty((gids.shape[0], self.shape[1]), dtype=np.float32)
        out[order] = self.store.take(gids[order])
        return out


# ---------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------


class LocalExecutor:
    """Runs tasks one after another in this process.

    Each per-cluster build already uses every core through numba threads, so on a
    single machine running clusters one at a time is the right default. Any object
    with a ``concurrent.futures``-style ``map(fn, iterable)`` (a process pool, or
    ``dask.distributed.Client.get_executor()``) can be passed instead, provided the
    work directory is visible to every worker.
    """

    def map(self, fn, iterable):
        return [fn(x) for x in iterable]


# ---------------------------------------------------------------------------
# work directory
# ---------------------------------------------------------------------------


class _WorkDir:
    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)
        os.makedirs(self.sub("shards"), exist_ok=True)
        os.makedirs(self.sub("graphs"), exist_ok=True)
        os.makedirs(self.sub("refine"), exist_ok=True)

    def sub(self, *names):
        return os.path.join(self.path, *names)

    def marker(self, name):
        return self.sub(f"{name}.done")

    def is_done(self, name):
        return os.path.exists(self.marker(name))

    def mark_done(self, name):
        with open(self.marker(name), "w") as f:
            f.write(str(time.time()))

    def clear(self, name):
        if os.path.exists(self.marker(name)):
            os.remove(self.marker(name))

    def read_json(self, name):
        with open(self.sub(name)) as f:
            return json.load(f)

    def results(self, report):
        return (
            np.load(self.sub("indices.npy"), mmap_mode="r"),
            np.load(self.sub("distances.npy"), mmap_mode="r"),
            report,
        )

    def completed(self, config, refine_probes, final_cfg):
        """Check every required phase, including any interrupted rebuild."""
        phases = ["final", "phase1", "phase2a", "phase2b", "phase3", "phase4"]
        if config["preflight_queries"]:
            phases.append("phase0")
        if refine_probes:
            phases.append("phase5")
        if not all(self.is_done(name) for name in phases):
            return False
        if refine_probes and self.read_json("phase5.json") != {"refine_probes": refine_probes}:
            return False
        return (
            self.read_json("final.json") == final_cfg
            and os.path.isfile(self.sub("report.json"))
        )

    def write_json(self, name, obj):
        tmp = self.sub(name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2, default=_json_default)
        os.replace(tmp, self.sub(name))

    def shard_ids(self, j):
        return self.sub("shards", f"c{j:05d}.ids.bin")

    def shard_vecs(self, j):
        return self.sub("shards", f"c{j:05d}.vecs.bin")

    def graph(self, j, kind):
        return self.sub("graphs", f"c{j:05d}.{kind}.npy")

    def refine(self, j, kind):
        return self.sub("refine", f"c{j:05d}.{kind}")

    def reset(self):
        """Remove only generated files. Never recursively delete a caller's directory."""
        root = Path(self.path)
        for name in (
            "phase0", "phase1", "phase2a", "phase2b", "phase3", "phase4",
            "phase5", "final", "search",
        ):
            self.clear(name)
        for name in (
            "report.json", "phase5.json", "final.json", "preflight_ids.npy",
            "preflight_knn_idx.npy", "preflight_knn_dist.npy", "centroids.npy",
            "offsets.npy", "labels.npy", "cluster_sizes.npy", "merged_idx.npy",
            "merged_dist.npy", "refined_idx.npy", "refined_dist.npy",
            "indices.npy", "distances.npy",
        ):
            (root / name).unlink(missing_ok=True)
        patterns = {
            "shards": r"c\d{5,}\.(ids|vecs)\.bin",
            "graphs": r"c\d{5,}\.(done|(idx|dist)\.npy)",
            "refine": r"c\d{5,}\.(done|query_ids\.bin|(ids|idx|dist)\.npy)",
            "search": r"spec\.json|c\d{5,}\.(done|index\.pkl|vecs\.npy)",
        }
        for folder, pattern in patterns.items():
            directory = root / folder
            if directory.is_dir():
                for path in directory.iterdir():
                    if re.fullmatch(pattern, path.name):
                        path.unlink()
        self.invalidate_global()

    def invalidate_global(self):
        """Invalidate indexes and shared row orders before changing their graph."""
        for marker in Path(self.sub("global")).glob("*.done"):
            if marker.with_suffix(".spec.json").is_file():
                marker.unlink()


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# shard writing
# ---------------------------------------------------------------------------


class _AppendWriter:
    """Buffers rows per key and appends them to per-key binary files.

    Files are opened only while flushing, so any number of keys can be written
    without exhausting file handles. Within a key, rows keep the order in which
    they were added.
    """

    def __init__(self, paths_for_key, n_keys, flush_bytes=1 << 28):
        self.paths_for_key = paths_for_key
        self.buffers = [[] for _ in range(n_keys)]
        self.counts = np.zeros(n_keys, dtype=np.int64)
        self.buffered = 0
        self.flush_bytes = flush_bytes

    def add(self, key, *arrays):
        self.buffers[key].append(arrays)
        self.counts[key] += arrays[0].shape[0]
        self.buffered += sum(a.nbytes for a in arrays)
        if self.buffered >= self.flush_bytes:
            self.flush()

    def flush(self):
        for key, chunks in enumerate(self.buffers):
            if not chunks:
                continue
            paths = self.paths_for_key(key)
            for a_i, path in enumerate(paths):
                with open(path, "ab") as f:
                    for chunk in chunks:
                        np.ascontiguousarray(chunk[a_i]).tofile(f)
            self.buffers[key] = []
        self.buffered = 0


def _group_by_label(labels):
    """Return ``(order, keys, starts)``: row indices grouped by label, with rows in
    increasing order inside each group. Labels < 0 are dropped."""
    n, s = labels.shape
    flat = labels.reshape(-1)
    rows = np.repeat(np.arange(n, dtype=np.int64), s)
    keep = flat >= 0
    flat, rows = flat[keep], rows[keep]
    order = np.argsort(flat, kind="stable")
    flat, rows = flat[order], rows[order]
    keys, starts = np.unique(flat, return_index=True)
    starts = np.append(starts, flat.shape[0])
    return rows, keys, starts


# ---------------------------------------------------------------------------
# pre-flight and diagnostics
# ---------------------------------------------------------------------------


def _block_topk(Q, query_ids, X, start, k):
    """Exact top-k of queries ``Q`` (global ids ``query_ids``) among block ``X``
    starting at row ``start``: ``(global ids int64, squared distances)``."""
    vals = power_values(Q, X)
    hit = (query_ids >= start) & (query_ids < start + X.shape[0])
    vals[np.flatnonzero(hit), query_ids[hit] - start] = np.inf
    kk = min(k, X.shape[0])
    ti, tv, _ = _row_top_s(vals, kk)
    return ti.astype(np.int64) + start, tv


def _topk_update(best_i, best_v, ti, tv, k):
    cand_i = np.concatenate([best_i, ti], axis=1)
    cand_v = np.concatenate([best_v, tv], axis=1)
    order = np.argsort(cand_v, axis=1, kind="stable")[:, :k]
    return (
        np.take_along_axis(cand_i, order, axis=1),
        np.take_along_axis(cand_v, order, axis=1),
    )


def _coassignment_ceiling(take, query_ids, pf_idx, centroids, s, offsets, c_sq,
                          c_dists, trim):
    """Share of the query rows' true neighbours that share a cluster with them.
    ``take(sorted_ids)`` returns rows."""
    q_lab, _ = assign_top_s(take(query_ids), centroids, s, offsets, c_sq, c_dists, trim)
    uniq, inv = np.unique(pf_idx.reshape(-1), return_inverse=True)
    n_lab, _ = assign_top_s(take(uniq), centroids, s, offsets, c_sq, c_dists, trim)
    nb_lab = n_lab[inv].reshape(pf_idx.shape[0], pf_idx.shape[1], s)
    q_l = q_lab[:, None, :, None]
    shared = (nb_lab[:, :, None, :] == q_l) & (q_l >= 0)
    ceiling = float(shared.any(axis=(2, 3)).mean())
    if ceiling < 0.9:
        warnings.warn(
            f"Only {ceiling:.1%} of sampled true neighbour pairs share a cluster; "
            "recall will be limited. Consider a larger spill or fewer clusters."
        )
    return ceiling


def _finalize_rows(ii, dd, start, metric, include_self):
    """Convert squared distances to the public metric and insert self entries,
    for rows ``start, start+1, ...``."""
    if metric == "euclidean":
        dd = np.sqrt(dd)
    elif metric == "cosine":
        dd = dd / 2.0
    if include_self:
        ii[:, 1:] = ii[:, :-1]
        dd[:, 1:] = dd[:, :-1]
        ii[:, 0] = np.arange(start, start + ii.shape[0], dtype=np.int32)
        dd[:, 0] = 0.0
    return ii, dd


# ---------------------------------------------------------------------------
# merging
# ---------------------------------------------------------------------------


@numba.njit(parallel=True, cache=True)
def _push_rows(heap_dist, heap_idx, local_rows, nbr_idx, nbr_dist):
    """Push neighbour lists into heap rows. ``local_rows`` must not repeat."""
    for r in numba.prange(local_rows.shape[0]):
        row = local_rows[r]
        for t in range(nbr_idx.shape[1]):
            j = nbr_idx[r, t]
            if j < 0:
                continue
            checked_heap_push(heap_dist[row], heap_idx[row], nbr_dist[r, t], j)


def _open_ids(path):
    if path.endswith(".bin"):
        n = os.path.getsize(path) // 8
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        return np.memmap(path, dtype=np.int64, mode="r", shape=(n,))
    return np.load(path, mmap_mode="r")


class _Source:
    """One sorted-by-global-id list of neighbour candidates."""

    def __init__(self, ids_path, idx_path, dist_path):
        self.ids_path, self.idx_path, self.dist_path = ids_path, idx_path, dist_path
        self.bounds = None

    def set_bounds(self, range_starts):
        ids = _open_ids(self.ids_path)
        self.bounds = np.searchsorted(ids, range_starts).astype(np.int64)
        del ids

    def slice(self, r):
        lo, hi = self.bounds[r], self.bounds[r + 1]
        if hi <= lo:
            return None
        ids = np.array(_open_ids(self.ids_path)[lo:hi])
        idx = np.array(np.load(self.idx_path, mmap_mode="r")[lo:hi])
        dist = np.array(np.load(self.dist_path, mmap_mode="r")[lo:hi])
        return ids, idx, dist


def _merge_sources(sources, n_rows, n_neighbors, out_idx, out_dist, range_rows, base=None):
    """k-way merge of sorted candidate sources into ``out_idx/out_dist`` (memmaps),
    range by range. If ``base`` is given as ``(idx, dist)`` arrays, its rows seed
    the heaps."""
    range_starts = np.append(
        np.arange(0, n_rows, range_rows, dtype=np.int64), np.int64(n_rows)
    )
    for src in sources:
        src.set_bounds(range_starts)
    for r in range(range_starts.shape[0] - 1):
        a, b = int(range_starts[r]), int(range_starts[r + 1])
        h_idx, h_dist, _ = make_heap(b - a, n_neighbors)
        if base is not None:
            _push_rows(
                h_dist,
                h_idx,
                np.arange(b - a, dtype=np.int64),
                np.ascontiguousarray(base[0][a:b], dtype=np.int32),
                np.ascontiguousarray(base[1][a:b], dtype=np.float32),
            )
        for src in sources:
            sl = src.slice(r)
            if sl is None:
                continue
            ids, idx, dist = sl
            _push_rows(
                h_dist,
                h_idx,
                (ids - a).astype(np.int64),
                np.ascontiguousarray(idx, dtype=np.int32),
                np.ascontiguousarray(dist, dtype=np.float32),
            )
        deheap_sort(h_idx, h_dist)
        out_idx[a:b] = h_idx
        out_dist[a:b] = h_dist
    out_idx.flush()
    out_dist.flush()


# ---------------------------------------------------------------------------
# per-cluster tasks
# ---------------------------------------------------------------------------


def _load_shard(wd, j, n_features):
    ids = np.fromfile(wd.shard_ids(j), dtype=np.int64)
    vecs = np.fromfile(wd.shard_vecs(j), dtype=np.float32).reshape(-1, n_features)
    return ids, vecs


def _exact_knn(vecs, n_neighbors, block=2048):
    """Exact k-NN within a small set; squared euclidean, self excluded, -1 padded."""
    n = vecs.shape[0]
    k_eff = min(n_neighbors, n - 1)
    idx = np.full((n, n_neighbors), -1, dtype=np.int32)
    dist = np.full((n, n_neighbors), np.inf, dtype=np.float32)
    if k_eff <= 0:
        return idx, dist
    for a in range(0, n, block):
        b = min(n, a + block)
        vals = power_values(vecs[a:b], vecs)
        vals[np.arange(b - a), np.arange(a, b)] = np.inf
        top_i, top_v, _ = _row_top_s(vals, k_eff)
        idx[a:b, :k_eff] = top_i
        dist[a:b, :k_eff] = top_v
    return idx, dist


@numba.njit(parallel=True, fastmath=True, cache=True)
def _score_cluster_neighbors(vecs, idx):
    """Recover squared L2 on the original shard, even for nonpositive dots."""
    dist = np.empty(idx.shape, np.float32)
    for i in numba.prange(len(idx)):
        for j in range(idx.shape[1]):
            q = idx[i, j]
            if q < 0:
                dist[i, j] = np.inf
            else:
                value = np.float32(0)
                for d in range(vecs.shape[1]):
                    diff = vecs[i, d] - vecs[q, d]
                    value += diff * diff
                dist[i, j] = value
    return dist


def _cluster_graph(
    ids, vecs, j, n_neighbors, build_width, seed, n_jobs, brute_force_threshold,
    nndescent_kwds, metric="euclidean",
):
    """k-NN graph of one cluster's rows, as global ids and squared euclidean
    distances (self excluded, -1 padded)."""
    from pynndescent import NNDescent

    n = ids.shape[0]
    if n <= max(brute_force_threshold, build_width + 1):
        idx, dist = _exact_knn(vecs, n_neighbors)
    else:
        kwds = dict(nndescent_kwds or {})
        # The outer cosine build already normalizes the rows. Only change
        # the inner metric when it actually uses overlapping leaders.
        if metric == "cosine":
            kwds["tree_init"] = resolve_tree_init(
                kwds.get("tree_init", "auto"), vecs, metric, kwds.get("n_trees"),
                kwds.get("leaf_size"), kwds.get("max_rptree_depth", 200),
                kwds.get("tree_codes", "auto"), kwds.get("init_graph"), False,
                shard_width=build_width,
            )
        leaders = metric == "cosine" and kwds["tree_init"] == "leaders"
        index = NNDescent(
            vecs,
            metric="cosine" if leaders else "euclidean",
            n_neighbors=build_width,
            random_state=(seed + int(j)) % 2**32,
            n_jobs=n_jobs,
            **kwds,
        )
        # Use the internal graph to avoid inserting the public self entry.
        idx, dist = index._neighbor_graph
        # Entries past the k-th of a cluster's list can never enter the merged
        # top-k, since that list alone already offers k closer candidates.
        idx = np.array(idx[:, :n_neighbors], dtype=np.int32)
        if leaders:
            # The merge, certification and optional refinement all require
            # squared distances, not the index's log-transformed scores.
            original_threads = numba.get_num_threads()
            try:
                if n_jobs not in (None, -1):
                    numba.set_num_threads(n_jobs)
                dist = _score_cluster_neighbors(vecs, idx)
            finally:
                numba.set_num_threads(original_threads)
        else:
            dist = np.array(dist[:, :n_neighbors], dtype=np.float32)
        del index
    gidx = np.where(idx >= 0, ids[np.maximum(idx, 0)], -1).astype(np.int32)
    return gidx, dist


def _build_cluster_task(
    j,
    work_dir,
    n_features,
    n_neighbors,
    build_width,
    seed,
    n_jobs,
    brute_force_threshold,
    nndescent_kwds,
    verbose,
    metric,
):
    wd = _WorkDir(work_dir)
    name = f"graphs/c{j:05d}"
    if wd.is_done(name):
        return j
    ids, vecs = _load_shard(wd, j, n_features)
    n = ids.shape[0]
    t0 = time.time()
    gidx, dist = _cluster_graph(
        ids, vecs, j, n_neighbors, build_width, seed, n_jobs,
        brute_force_threshold, nndescent_kwds, metric,
    )
    np.save(wd.graph(j, "idx"), gidx)
    np.save(wd.graph(j, "dist"), dist)
    wd.mark_done(name)
    if verbose:
        print(ts(), f"cluster {j}: {n} rows built in {time.time() - t0:.1f}s")
    return j


def _refine_cluster_task(
    j, work_dir, store, n_features, n_neighbors, seed, n_jobs, nndescent_kwds, verbose
):
    from pynndescent import NNDescent

    wd = _WorkDir(work_dir)
    name = f"refine/c{j:05d}"
    if wd.is_done(name):
        return j
    q_ids = np.fromfile(wd.refine(j, "query_ids.bin"), dtype=np.int64)
    if q_ids.shape[0] == 0:
        wd.mark_done(name)
        return j
    ids, vecs = _load_shard(wd, j, n_features)
    queries = store.take(q_ids)
    k_eff = min(n_neighbors, ids.shape[0])
    if ids.shape[0] <= n_neighbors + 1:
        vals = power_values(queries, vecs)
        li, ld, _ = _row_top_s(vals, k_eff)
    else:
        gidx = np.load(wd.graph(j, "idx"))
        gdist = np.load(wd.graph(j, "dist"))
        lidx = np.searchsorted(ids, np.maximum(gidx, 0)).astype(np.int32)
        lidx[gidx < 0] = -1
        kwds = dict(nndescent_kwds or {})
        kwds.pop("n_iters", None)
        index = NNDescent(
            vecs,
            metric="euclidean",
            n_neighbors=n_neighbors,
            init_graph=lidx,
            init_dist=gdist,
            n_iters=0,
            random_state=(seed + int(j)) % 2**32,
            n_jobs=n_jobs,
            **kwds,
        )
        li, ld = index.query(queries, k=k_eff)
        ld = (ld.astype(np.float32)) ** 2
        del index
    res_idx = np.full((q_ids.shape[0], n_neighbors), -1, dtype=np.int32)
    res_dist = np.full((q_ids.shape[0], n_neighbors), np.inf, dtype=np.float32)
    res_idx[:, :k_eff] = np.where(li >= 0, ids[np.maximum(li, 0)], -1)
    res_dist[:, :k_eff] = ld
    # A query row may be a member of no other cluster, but never returns itself
    # here since it is not in this cluster; guard anyway.
    res_dist[res_idx == q_ids[:, None]] = np.inf
    res_idx[res_idx == q_ids[:, None]] = -1
    np.save(wd.refine(j, "ids.npy"), q_ids)
    np.save(wd.refine(j, "idx.npy"), res_idx)
    np.save(wd.refine(j, "dist.npy"), res_dist)
    wd.mark_done(name)
    if verbose:
        print(ts(), f"refine cluster {j}: {q_ids.shape[0]} queries")
    return j


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def _choose_n_clusters(n_rows, spill, memory_budget_rows):
    c = 2
    while spill * n_rows / c > 0.85 * memory_budget_rows:
        c *= 2
    return int(max(c, 2 * spill))


def _make_config(
    N, d, kind, n_neighbors, memory_budget_rows, n_clusters, spill, cap_headroom,
    random_state, sample_size, emeans_epochs, revival, spill_tau, preflight_queries,
    brute_force_threshold, build_width,
):
    """Validate the arguments and return ``(config, cap_fraction)``."""
    n_neighbors = _check_count("n_neighbors", n_neighbors)
    spill = _check_count("spill", spill)
    sample_size = _check_count("sample_size", sample_size)
    emeans_epochs = _check_count("emeans_epochs", emeans_epochs)
    preflight_queries = _check_count("preflight_queries", preflight_queries, 0)
    brute_force_threshold = _check_count("brute_force_threshold", brute_force_threshold, 0)
    if spill_tau is not None:
        if preflight_queries == 0:
            raise ValueError("spill_tau needs the pre-flight (preflight_queries > 0)")
        if not np.isfinite(spill_tau) or spill_tau < 0:
            raise ValueError("spill_tau must be finite and nonnegative")
    if not 0 <= cap_headroom < 1:
        raise ValueError("cap_headroom must be in [0, 1)")
    if memory_budget_rows is not None:
        memory_budget_rows = _check_count("memory_budget_rows", memory_budget_rows)
    if build_width is not None:
        build_width = _check_count("build_width", build_width)
    if N >= INT32_MAX:
        raise ValueError("At most 2**31 - 1 rows are supported")
    if n_neighbors >= N:
        raise ValueError("n_neighbors must be smaller than the number of rows")

    if n_clusters is None:
        if memory_budget_rows is None:
            raise ValueError("Give memory_budget_rows or n_clusters")
        n_clusters = _choose_n_clusters(N, spill, memory_budget_rows)
    n_clusters = min(_check_count("n_clusters", n_clusters), N)
    if sample_size < n_clusters:
        raise ValueError("sample_size must be at least n_clusters")
    if spill >= n_clusters:
        raise ValueError("spill must be smaller than the number of clusters")
    cap_rows = (
        int(memory_budget_rows)
        if memory_budget_rows is not None
        else int(np.ceil(1.25 * spill * N / n_clusters))
    )
    cap_fraction = cap_rows * (1.0 - cap_headroom) / N
    if cap_fraction * n_clusters < spill:
        raise ValueError(
            "memory_budget_rows is too small for this many clusters: "
            f"{n_clusters} clusters of at most {cap_rows} rows cannot hold "
            f"{spill} copies of {N} rows"
        )
    seed = (
        _check_count("random_state", random_state, 0)
        if random_state is not None
        else int(np.random.randint(0, INT32_MAX))
    )
    if seed >= 2**32:
        raise ValueError("random_state must be smaller than 2**32")
    build_width = int(max(build_width or 2 * n_neighbors, n_neighbors))
    # e-means streams the sample from the store in chunks of at most cap_rows
    # rows, so the sample size is not limited by the memory budget.
    sample_size = int(min(sample_size, N))
    preflight_queries = int(min(preflight_queries, N))

    config = dict(
        n_rows=N,
        n_features=d,
        n_neighbors=int(n_neighbors),
        metric=kind,
        n_clusters=n_clusters,
        spill=int(spill),
        cap_rows=cap_rows,
        cap_headroom=float(cap_headroom),
        random_state=seed,
        sample_size=sample_size,
        emeans_epochs=int(emeans_epochs),
        revival=revival,
        spill_tau=spill_tau,
        preflight_queries=preflight_queries,
        brute_force_threshold=int(brute_force_threshold),
        build_width=build_width,
    )
    return config, cap_fraction


def build_knn_graph(
    data,
    n_neighbors=15,
    metric="euclidean",
    memory_budget_rows=None,
    n_clusters=None,
    spill=3,
    cap_headroom=0.1,
    work_dir=None,
    executor=None,
    n_jobs=-1,
    random_state=None,
    sample_size=1_000_000,
    emeans_epochs=2,
    revival="mass",
    preflight_queries=1000,
    spill_tau=None,
    refine_probes=0,
    include_self=True,
    block_size=65536,
    merge_range_rows=1 << 20,
    brute_force_threshold=4096,
    build_width=None,
    nndescent_kwds=None,
    overwrite=False,
    return_report=False,
    verbose=False,
    framework_kwds=None,
):
    """Build an approximate k-NN graph of data that need not fit in memory.

    Parameters
    ----------
    data: array-like, np.memmap, path to a .npy file, a list of these, a dask array, a Ray Dataset, or a list of Ray object refs
        The rows. Arrays and files are read block by block (see
        :class:`BlockStore`) and intermediate data go to ``work_dir``. A dask
        array (chunked along rows), a Ray Dataset or a list of refs to 2D numpy
        blocks instead runs the shuffle, cluster builds and merge as dask or Ray
        tasks, with intermediate data in that framework's memory, which spills to
        disk (see :mod:`pynndescent.out_of_core_backends`). The result then comes
        back in the same form, one output block per input block.
    n_neighbors: int (default 15)
        Neighbours per row, with the same meaning as for :class:`NNDescent`.
    metric: "euclidean", "l2", "sqeuclidean" or "cosine"
        Distance to report. Cosine requires nonzero rows.
    memory_budget_rows: int
        Target maximum number of rows per cluster. Determines the number of
        clusters (smallest power of two whose mean spilled cluster is at most 85%
        of the budget). A cluster can exceed this sample-based target.
    n_clusters: int, optional
        Number of clusters, overriding the choice from ``memory_budget_rows``.
    spill: int (default 3)
        Number of clusters each row is assigned to. 3 suits embeddings, 4 harder
        data; recall falls quickly below 3.
    cap_headroom: float (default 0.1)
        The cap is enforced on a sample, so it is tightened by this fraction.
    work_dir: str, optional
        Dedicated, trusted directory for shards and intermediate graphs. To
        resume, the input rows and settings must match. Checking the rows takes
        one streaming pass. When omitted a temporary directory is used and the
        result is returned in memory.
    executor: optional
        Object with a ``map(fn, iterable)`` method used to run the per-cluster
        builds; defaults to running them in sequence in this process.
    n_jobs: int (default -1)
        Threads for each cluster build.
    random_state: int, optional
        Seed for the partition and per-cluster builds.
    sample_size: int (default 1e6)
        Rows sampled to fit the centroids. e-means reads them from the data in
        chunks of at most ``memory_budget_rows`` rows, so the sample can be larger
        than the budget. The offsets are fitted on at most 200,000 of them.
    emeans_epochs: int (default 2)
        Number of shuffled passes over the sample.
    revival: "mass" or "none"
        Dead-cluster revival in e-means.
    preflight_queries: int (default 1000)
        Rows whose exact k-NN are computed (one streaming brute-force pass) to
        report the co-assignment ceiling. 0 disables the pre-flight.
    spill_tau: float, optional (experimental)
        If set, drop a row's spilled assignments whose bisector margin exceeds
        ``spill_tau`` times the 90th percentile pre-flight k-NN radius.
    refine_probes: int (default 0, experimental)
        After merging, query each row against up to this many clusters that its
        current k-th neighbour distance does not rule out.
    include_self: bool (default True)
        Match :attr:`NNDescent.neighbor_graph`: each row is its own first neighbour
        and only ``n_neighbors - 1`` others are listed.
    build_width: int, optional
        ``n_neighbors`` used inside each cluster build (default
        ``2 * n_neighbors``). Wider builds are more accurate per cluster, and this
        is a cheaper way to raise recall than a larger spill; only the best
        ``n_neighbors`` of each list are kept for the merge.
    nndescent_kwds: dict, optional
        Extra keyword arguments for the per-cluster NNDescent builds.
        For cosine, automatic initialization uses overlapping leaders on
        shards with at least 100,000 rows when build_width is at most 32.
        Wider builds use the usual million-row threshold. Set tree_init to
        "leaders" or True here to force leaders or RP trees respectively.
        Small exact cluster builds bypass both initializers.
    overwrite: bool (default False)
        Rebuild in an existing PyNNDescent work directory. This invalidates
        previously prepared search indexes. Close any mapped indexes first.
    return_report: bool (default False)
        Also return a dict of diagnostics.
    framework_kwds: dict, optional
        Options for dask and Ray inputs; see
        :func:`pynndescent.out_of_core_backends.build`.

    Returns
    -------
    indices: array (n_rows, n_neighbors) int32
        Global row IDs, padded with -1 if fewer neighbours were found.
    distances: array (n_rows, n_neighbors) float32
        Distances in the requested metric. Both arrays are memory-mapped
        when a work directory is given.
    report: dict, if ``return_report``
        Timings, cluster sizes and any pre-flight diagnostics.
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"metric must be one of {sorted(SUPPORTED_METRICS)} for out-of-core "
            f"builds, got {metric!r}"
        )
    kind = SUPPORTED_METRICS[metric]
    if revival not in ("mass", "none"):
        raise ValueError("revival must be 'mass' or 'none'")
    refine_probes = _check_count("refine_probes", refine_probes, 0)
    merge_range_rows = _check_count("merge_range_rows", merge_range_rows)

    framework = _framework_of(data)
    if framework is not None:
        if work_dir is not None or refine_probes:
            raise ValueError(
                f"work_dir and refine_probes apply to array and file inputs, not "
                f"{framework} inputs, which use {framework}'s own storage and "
                "recovery"
            )
        from pynndescent import out_of_core_backends

        return out_of_core_backends.build(
            framework, data, kind=kind, n_neighbors=n_neighbors,
            memory_budget_rows=memory_budget_rows, n_clusters=n_clusters,
            spill=spill, cap_headroom=cap_headroom, n_jobs=n_jobs,
            random_state=random_state, sample_size=sample_size,
            emeans_epochs=emeans_epochs, revival=revival,
            preflight_queries=preflight_queries, spill_tau=spill_tau,
            include_self=include_self, brute_force_threshold=brute_force_threshold,
            build_width=build_width, nndescent_kwds=nndescent_kwds,
            return_report=return_report, verbose=verbose, **(framework_kwds or {}),
        )

    store = BlockStore(data, block_size=block_size, normalize=(kind == "cosine"))
    N, d = store.n_rows, store.n_features
    config, cap_fraction = _make_config(
        N, d, kind, n_neighbors, memory_budget_rows, n_clusters, spill,
        cap_headroom, random_state, sample_size, emeans_epochs, revival,
        spill_tau, preflight_queries, brute_force_threshold, build_width,
    )

    # Resuming a merge with a different input or different cluster builds
    # would silently mix graphs, even if both datasets have the same shape.
    options = dict(nndescent_kwds or {})
    if kind == "cosine":
        options.setdefault("tree_init", "auto")
    config["graph_options"] = json.loads(json.dumps(options, default=_json_default))
    config["data_digest"] = None
    if work_dir is not None:
        root = Path(work_dir)
        if any((root / name).is_symlink() for name in (
            "config.json", "shards", "graphs", "refine", "global", "search"
        )):
            raise ValueError("work_dir must not contain symbolic links to build directories")
        config_path = root / "config.json"
        if config_path.is_file():
            with config_path.open() as f:
                old = json.load(f)
            if not isinstance(old, dict) or not set(_CONFIG_KEYS).issubset(old):
                raise ValueError("Unrecognized work_dir configuration. Use a new directory")
            if random_state is None and not overwrite:
                config["random_state"] = old["random_state"]
        elif root.exists() and any(root.iterdir()):
            raise ValueError("Use an empty work_dir or an existing PyNNDescent build")
        # An existing build already validated these bytes. A different digest
        # will be rejected before resuming. Validate replacements before reset.
        config["data_digest"] = store._input_digest(
            validate=overwrite or not config_path.is_file()
        )
    temp_dir = None
    if work_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="pynnd_ooc_")
        work_dir = temp_dir
    try:
        result = _run(
            store,
            config,
            work_dir,
            executor or LocalExecutor(),
            n_jobs,
            cap_fraction,
            refine_probes,
            include_self,
            merge_range_rows,
            nndescent_kwds,
            overwrite,
            verbose,
        )
        if temp_dir is not None:
            result = (np.array(result[0]), np.array(result[1]), result[2])
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if return_report:
        return result
    return result[0], result[1]


def _run(
    store,
    config,
    work_dir,
    executor,
    n_jobs,
    cap_fraction,
    refine_probes,
    include_self,
    merge_range_rows,
    nndescent_kwds,
    overwrite,
    verbose,
):
    wd = _WorkDir(work_dir)
    graph_name = "refined" if refine_probes else "merged"
    final_cfg = {"graph": graph_name, "include_self": bool(include_self)}
    if os.path.exists(wd.sub("config.json")):
        old = wd.read_json("config.json")
        if overwrite:
            wd.reset()
        elif any(old.get(key) != config[key] for key in _CONFIG_KEYS):
            raise ValueError(
                f"{work_dir} holds a build with different settings or data; use a new "
                "work_dir or overwrite=True"
            )
        elif wd.completed(config, refine_probes, final_cfg):
            # Avoid resampling, loading intermediate arrays or rewriting the
            # metadata when all phases and the requested output already match.
            return wd.results(wd.read_json("report.json"))
    wd.write_json("config.json", config)
    report = (
        wd.read_json("report.json") if os.path.exists(wd.sub("report.json")) else {}
    )
    report.setdefault("timings", {})

    N, d = config["n_rows"], config["n_features"]
    k, C, s = config["n_neighbors"], config["n_clusters"], config["spill"]
    rng = np.random.RandomState(config["random_state"])
    sample_ids = np.sort(rng.choice(N, config["sample_size"], replace=False))
    query_ids = np.sort(rng.choice(N, config["preflight_queries"], replace=False))

    def log(*args):
        if verbose:
            print(ts(), *args)

    # ---- phase 0: pre-flight exact k-NN of query rows ----------------------
    if config["preflight_queries"] > 0 and not wd.is_done("phase0"):
        t0 = time.time()
        log("phase 0: exact k-NN of", query_ids.shape[0], "query rows")
        Q = store.take(query_ids)
        best_i = np.full((Q.shape[0], k), -1, dtype=np.int64)
        best_v = np.full((Q.shape[0], k), np.inf, dtype=np.float32)
        for start, X in store.iter_blocks():
            ti, tv = _block_topk(Q, query_ids, X, start, k)
            best_i, best_v = _topk_update(best_i, best_v, ti, tv, k)
        np.save(wd.sub("preflight_ids.npy"), query_ids)
        np.save(wd.sub("preflight_knn_idx.npy"), best_i)
        np.save(wd.sub("preflight_knn_dist.npy"), best_v)
        report["timings"]["phase0"] = time.time() - t0
        wd.mark_done("phase0")

    radius = None
    if config["preflight_queries"] > 0:
        pf_dist = np.load(wd.sub("preflight_knn_dist.npy"))
        radius = float(np.quantile(np.sqrt(pf_dist[:, -1]), 0.9))
        report["preflight_knn_radius_p90"] = radius

    # ---- phase 1: coarse centroids ----------------------------------------
    if not wd.is_done("phase1"):
        t0 = time.time()
        log("phase 1: e-means,", C, "clusters on", sample_ids.shape[0], "rows")
        centroids = emeans(
            _SampleRows(store, sample_ids),
            C,
            chunk_rows=config["cap_rows"],
            n_epochs=config["emeans_epochs"],
            revival=config["revival"],
            random_state=config["random_state"],
            verbose=verbose,
        )
        np.save(wd.sub("centroids.npy"), centroids)
        report["timings"]["phase1"] = time.time() - t0
        wd.mark_done("phase1")
    centroids = np.load(wd.sub("centroids.npy"))
    c_sq = np.einsum("ij,ij->i", centroids, centroids)
    c_dists = centroid_distance_matrix(centroids)

    # ---- phase 2a: capped offsets ------------------------------------------
    if not wd.is_done("phase2a"):
        t0 = time.time()
        bal_ids = sample_ids
        if bal_ids.shape[0] > 200_000:
            bal_ids = np.sort(rng.choice(sample_ids, 200_000, replace=False))
        bal = store.take(bal_ids)
        offsets, max_share = balance_offsets(bal, centroids, s, cap_fraction)
        np.save(wd.sub("offsets.npy"), offsets)
        report["offset_sample_max_share"] = max_share
        report["timings"]["phase2a"] = time.time() - t0
        log(f"phase 2a: offsets fitted, sample max share {max_share:.4f}")
        wd.mark_done("phase2a")
    offsets = np.load(wd.sub("offsets.npy"))
    trim = None
    if config["spill_tau"] is not None:
        trim = config["spill_tau"] * radius

    # Co-assignment ceiling: share of the query rows' true neighbours that share
    # a cluster with them.
    if config["preflight_queries"] > 0 and "coassignment_ceiling" not in report:
        pf_idx = np.load(wd.sub("preflight_knn_idx.npy"))
        ceiling = _coassignment_ceiling(
            store.take, query_ids, pf_idx, centroids, s, offsets, c_sq, c_dists, trim
        )
        report["coassignment_ceiling"] = ceiling
        log(f"co-assignment ceiling {ceiling:.4f}")

    # ---- phase 2b: assignment and shard writing ----------------------------
    if not wd.is_done("phase2b"):
        t0 = time.time()
        log("phase 2b: assigning rows to", s, "of", C, "clusters")
        for j in range(C):
            for p in (wd.shard_ids(j), wd.shard_vecs(j)):
                if os.path.exists(p):
                    os.remove(p)
        labels_out = np.lib.format.open_memmap(
            wd.sub("labels.npy"), mode="w+", dtype=np.int32, shape=(N, s)
        )
        writer = _AppendWriter(lambda j: (wd.shard_ids(j), wd.shard_vecs(j)), C)
        for start, X in store.iter_blocks():
            labels, _ = assign_top_s(X, centroids, s, offsets, c_sq, c_dists, trim)
            labels_out[start : start + X.shape[0]] = labels
            rows, keys, starts = _group_by_label(labels)
            gids = np.arange(start, start + X.shape[0], dtype=np.int64)
            for t, j in enumerate(keys):
                sel = rows[starts[t] : starts[t + 1]]
                writer.add(int(j), gids[sel], X[sel])
        writer.flush()
        labels_out.flush()
        del labels_out
        sizes = writer.counts
        np.save(wd.sub("cluster_sizes.npy"), sizes)
        report["timings"]["phase2b"] = time.time() - t0
        wd.mark_done("phase2b")
    sizes = np.load(wd.sub("cluster_sizes.npy"))
    report["cluster_size_max"] = int(sizes.max())
    report["cluster_size_mean"] = float(sizes.mean())
    report["replication_factor"] = float(sizes.sum() / N)
    if sizes.max() > config["cap_rows"]:
        warnings.warn(
            f"The largest cluster has {int(sizes.max())} rows, over the budget of "
            f"{config['cap_rows']}; it will be built anyway."
        )

    # ---- phase 3: per-cluster builds ---------------------------------------
    if not wd.is_done("phase3"):
        t0 = time.time()
        log("phase 3: building", C, "cluster graphs")
        task = partial(
            _build_cluster_task,
            work_dir=work_dir,
            n_features=d,
            n_neighbors=k,
            build_width=config["build_width"],
            metric=config["metric"],
            seed=config["random_state"],
            n_jobs=n_jobs,
            brute_force_threshold=config["brute_force_threshold"],
            nndescent_kwds=nndescent_kwds,
            verbose=verbose,
        )
        active = [int(j) for j in np.argsort(-sizes, kind="stable") if sizes[j] > 0]
        list(executor.map(task, active))
        report["timings"]["phase3"] = time.time() - t0
        wd.mark_done("phase3")

    # ---- phase 4: merge ----------------------------------------------------
    if not wd.is_done("phase4"):
        wd.invalidate_global()
        wd.clear("phase5")
        wd.clear("final")
        t0 = time.time()
        log("phase 4: merging")
        m_idx = np.lib.format.open_memmap(
            wd.sub("merged_idx.npy"), mode="w+", dtype=np.int32, shape=(N, k)
        )
        m_dist = np.lib.format.open_memmap(
            wd.sub("merged_dist.npy"), mode="w+", dtype=np.float32, shape=(N, k)
        )
        sources = [
            _Source(wd.shard_ids(j), wd.graph(j, "idx"), wd.graph(j, "dist"))
            for j in range(C)
            if sizes[j] > 0
        ]
        _merge_sources(sources, N, k, m_idx, m_dist, merge_range_rows)
        del m_idx, m_dist
        report["timings"]["phase4"] = time.time() - t0
        wd.mark_done("phase4")

    # ---- phase 5: certify-and-query refinement (experimental) --------------
    if refine_probes > 0:
        p5 = {"refine_probes": int(refine_probes)}
        if os.path.exists(wd.sub("phase5.json")) and wd.read_json("phase5.json") != p5:
            wd.clear("phase5")
        if not wd.is_done("phase5"):
            wd.invalidate_global()
            wd.clear("final")
            t0 = time.time()
            log("phase 5: certification and refinement queries")
            m_dist = np.load(wd.sub("merged_dist.npy"), mmap_mode="r")
            labels_all = np.load(wd.sub("labels.npy"), mmap_mode="r")
            for j in range(C):
                p = wd.refine(j, "query_ids.bin")
                if os.path.exists(p):
                    os.remove(p)
                wd.clear(f"refine/c{j:05d}")
            writer = _AppendWriter(lambda j: (wd.refine(j, "query_ids.bin"),), C)
            n_uncert = 0
            n_pairs = 0
            for start, X in store.iter_blocks():
                stop = start + X.shape[0]
                kth = np.sqrt(np.asarray(m_dist[start:stop, -1]))
                n_bad, worst = certify(
                    X,
                    np.asarray(labels_all[start:stop]),
                    kth,
                    centroids,
                    offsets,
                    c_sq,
                    c_dists,
                    max_report=refine_probes,
                )
                n_uncert += int((n_bad > 0).sum())
                rows, keys, starts = _group_by_label(worst)
                for t, j in enumerate(keys):
                    sel = rows[starts[t] : starts[t + 1]]
                    n_pairs += sel.shape[0]
                    writer.add(int(j), (start + sel).astype(np.int64))
            writer.flush()
            del m_dist, labels_all
            report["uncertified_fraction"] = n_uncert / N
            report["refine_queries"] = n_pairs
            log(f"{n_uncert / N:.2%} rows uncertified; {n_pairs} refinement queries")
            for j in range(C):
                p = wd.refine(j, "query_ids.bin")
                if not os.path.exists(p):
                    open(p, "wb").close()
            task = partial(
                _refine_cluster_task,
                work_dir=work_dir,
                store=store,
                n_features=d,
                n_neighbors=k,
                seed=config["random_state"],
                n_jobs=n_jobs,
                nndescent_kwds=nndescent_kwds,
                verbose=verbose,
            )
            active = [j for j in range(C) if writer.counts[j] > 0 and sizes[j] > 0]
            list(executor.map(task, active))
            base = (
                np.load(wd.sub("merged_idx.npy"), mmap_mode="r"),
                np.load(wd.sub("merged_dist.npy"), mmap_mode="r"),
            )
            r_idx = np.lib.format.open_memmap(
                wd.sub("refined_idx.npy"), mode="w+", dtype=np.int32, shape=(N, k)
            )
            r_dist = np.lib.format.open_memmap(
                wd.sub("refined_dist.npy"), mode="w+", dtype=np.float32, shape=(N, k)
            )
            sources = [
                _Source(
                    wd.refine(j, "ids.npy"),
                    wd.refine(j, "idx.npy"),
                    wd.refine(j, "dist.npy"),
                )
                for j in active
            ]
            _merge_sources(sources, N, k, r_idx, r_dist, merge_range_rows, base=base)
            del r_idx, r_dist, base
            report["timings"]["phase5"] = time.time() - t0
            wd.write_json("phase5.json", p5)
            wd.mark_done("phase5")

    # ---- finalize: public distances and self entries -----------------------
    if os.path.exists(wd.sub("final.json")):
        previous = wd.read_json("final.json")
        if previous["graph"] != graph_name:
            wd.invalidate_global()
        if previous != final_cfg:
            wd.clear("final")
    if not wd.is_done("final"):
        g_idx = np.load(wd.sub(f"{graph_name}_idx.npy"), mmap_mode="r")
        g_dist = np.load(wd.sub(f"{graph_name}_dist.npy"), mmap_mode="r")
        o_idx = np.lib.format.open_memmap(
            wd.sub("indices.npy"), mode="w+", dtype=np.int32, shape=(N, k)
        )
        o_dist = np.lib.format.open_memmap(
            wd.sub("distances.npy"), mode="w+", dtype=np.float32, shape=(N, k)
        )
        for a in range(0, N, merge_range_rows):
            b = min(N, a + merge_range_rows)
            ii, dd = _finalize_rows(
                np.array(g_idx[a:b]), np.array(g_dist[a:b]), a,
                config["metric"], include_self,
            )
            o_idx[a:b] = ii
            o_dist[a:b] = dd
        o_idx.flush()
        o_dist.flush()
        del o_idx, o_dist, g_idx, g_dist
        wd.write_json("final.json", final_cfg)
        wd.mark_done("final")

    wd.write_json("report.json", report)
    return wd.results(report)
