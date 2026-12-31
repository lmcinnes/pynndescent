"""Optional transformations of SQ4 search codes, independent of graph construction."""

import numba
import numpy as np


def rotation_weights(dim, seed):
    """Seeded signs, scaled for the normalized Hadamard of each block."""
    rng = np.random.default_rng(seed)
    weights = rng.choice(np.array([-1, 1], dtype=np.float32), size=dim)
    start = 0
    while start < dim:
        size = 1 << ((dim - start).bit_length() - 1)
        weights[start : start + size] /= np.sqrt(np.float32(size))
        start += size
    return weights


@numba.njit(cache=True)
def rotate_query(x, weights):
    """Signed Walsh-Hadamard transform in descending power-of-two blocks."""
    out = np.empty(weights.size, dtype=np.float32)
    for j in range(weights.size):
        out[j] = x[j] * weights[j]
    start = 0
    while start < weights.size:
        size = 1
        while 2 * size <= weights.size - start:
            size *= 2
        half = 1
        while half < size:
            for base in range(start, start + size, 2 * half):
                for i in range(base, base + half):
                    a, b = out[i], out[i + half]
                    out[i], out[i + half] = a + b, a - b
            half *= 2
        start += size
    return out


@numba.njit(parallel=True, cache=True)
def rotate_rows(rows, weights):
    out = np.empty(rows.shape, dtype=np.float32)
    for i in numba.prange(rows.shape[0]):
        out[i] = rotate_query(rows[i], weights)
    return out


def rotation_block_size(dim):
    # Bound the float32 scratch to 128 MiB even for wide embeddings.
    return max(1, min(16384, (32 * 1024 * 1024) // dim))


def query_moments(queries):
    """Low-rank plus diagonal model of MIPS query second moments.

    Work on unpadded learn queries. For short queries, model seven leading
    covariance directions explicitly, in addition to the mean. Penalize changes
    to independent per-coordinate rounding with four times the residual variance.
    """
    n, d = queries.shape
    sample = np.asarray(queries[:: (n + 4095) // 4096], dtype=np.float64)
    mean = sample.mean(axis=0)
    centered = sample - mean
    variance = np.mean(centered * centered, axis=0)
    if 8 <= d <= 512:
        values, vectors = np.linalg.eigh(centered.T @ centered / len(sample))
        factors = vectors[:, -7:] * np.sqrt(np.maximum(values[-7:], 0.0))
        variance = np.maximum(variance - np.sum(factors * factors, axis=1), 0.0)
        directions = np.column_stack((mean * 0.5, factors))
    else:
        directions = mean[:, None]
    return np.ascontiguousarray(directions, dtype=np.float32), (4 * variance).astype(np.float32)


@numba.njit(cache=True, parallel=True)
def _adjust_codes(data, codes, offsets, scales, directions, variance, inverse):
    """One coordinate descent pass minimizing expected squared dot error.

    For reconstruction error e keep directions.T @ e up to date, so picking
    the best of 16 codes takes O(rank) time per coordinate.
    """
    rank = directions.shape[1]
    for i in numba.prange(data.shape[0]):
        residual = np.zeros(rank, dtype=np.float32)
        for j in range(data.shape[1]):
            code = (codes[i, j // 2] >> (4 * (j % 2))) & 15
            error = offsets[j] + scales[j] * np.float32(code) - data[i, j]
            for r in range(rank):
                residual[r] += directions[j, r] * error
        for j in range(data.shape[1]):
            shift = 4 * (j % 2)
            byte = codes[i, j // 2]
            old = np.float32((byte >> shift) & 15)
            error = offsets[j] + scales[j] * old - data[i, j]
            dot = np.float32(0.0)
            for r in range(rank):
                dot += directions[j, r] * residual[r]
            target = old - (dot + variance[j] * error) * inverse[j]
            new = np.floor(min(np.float32(15), max(np.float32(0), target)) + np.float32(0.5))
            codes[i, j // 2] = (byte & ~(15 << shift)) | (int(new) << shift)
            change = (new - old) * scales[j]
            for r in range(rank):
                residual[r] += directions[j, r] * change


def adjust_sq4(data, codes, offsets, scales, directions, variance):
    second = np.sum(directions * directions, axis=1) + variance
    denom = scales * second
    inverse = np.divide(1, denom, out=np.zeros_like(denom), where=denom > 0)
    _adjust_codes(data, codes, offsets, scales, directions, variance, inverse)
