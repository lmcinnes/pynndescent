# Author: Leland McInnes <leland.mcinnes@gmail.com>
#
# License: BSD 2 clause

import sys
import time

import numba
import numpy as np



# ---------------------------------------------------------------------------
# Graph update buffers are float32 arrays of (p, q, d) records. The vertex ids p
# and q are stored as the raw bits of an int32, not converted to float32 values,
# which could not represent ids above 2**24 exactly. These intrinsics
# reinterpret the bits (an LLVM bitcast, which costs nothing). Never perform
# arithmetic or comparisons on the float32 form of an id.
# ---------------------------------------------------------------------------
from numba import types as _nb_types
from numba.extending import intrinsic as _nb_intrinsic
from llvmlite import ir as _llvm_ir


@_nb_intrinsic
def int32_bits_as_float32(typingctx, x):
    """Store an integer vertex id in a float32 slot without changing its bits."""
    if not isinstance(x, _nb_types.Integer):
        return None

    def codegen(context, builder, sig, args):
        val = context.cast(builder, args[0], sig.args[0], _nb_types.int32)
        return builder.bitcast(val, _llvm_ir.FloatType())

    return _nb_types.float32(x), codegen


@_nb_intrinsic
def float32_bits_as_int32(typingctx, x):
    """Recover a vertex id stored with int32_bits_as_float32."""
    if not isinstance(x, _nb_types.Float) or x.bitwidth != 32:
        return None

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], _llvm_ir.IntType(32))

    return _nb_types.int32(x), codegen


@_nb_intrinsic
def float16_bits_as_float32(typingctx, x):
    """Widen IEEE half precision bits (stored as uint16) to float32.

    numba has no CPU float16 type; this bitcasts to LLVM ``half`` and extends,
    which vectorizes to ``vcvtph2ps`` on CPUs with F16C.
    """
    if x != _nb_types.uint16:
        return None

    def codegen(context, builder, sig, args):
        half = builder.bitcast(args[0], _llvm_ir.HalfType())
        return builder.fpext(half, _llvm_ir.FloatType())

    return _nb_types.float32(x), codegen


def _emit_prefetch(context, builder, pointer):
    from numba.core import cgutils

    byte_pointer = _llvm_ir.IntType(8).as_pointer()
    int32 = _llvm_ir.IntType(32)
    function_type = _llvm_ir.FunctionType(
        _llvm_ir.VoidType(), [byte_pointer, int32, int32, int32]
    )
    prefetch = cgutils.get_or_insert_function(
        builder.module, function_type, "llvm.prefetch.p0"
    )
    # read access, high temporal locality, data cache
    builder.call(
        prefetch,
        [builder.bitcast(pointer, byte_pointer), int32(0), int32(3), int32(1)],
    )


@_nb_intrinsic
def prefetch_element(typingctx, data, row, col):
    """Hint the CPU to fetch the cache line holding ``data[row, col]`` (2-D C array)."""
    if not isinstance(data, _nb_types.Array) or data.ndim != 2:
        return None

    def codegen(context, builder, sig, args):
        from numba.core import cgutils

        array_type = sig.args[0]
        array = context.make_array(array_type)(context, builder, args[0])
        r = context.cast(builder, args[1], sig.args[1], _nb_types.intp)
        c = context.cast(builder, args[2], sig.args[2], _nb_types.intp)
        pointer = cgutils.get_item_pointer(
            context, builder, array_type, array, [r, c], wraparound=False
        )
        _emit_prefetch(context, builder, pointer)
        return context.get_dummy_value()

    return _nb_types.void(data, row, col), codegen


MADV_WILLNEED = 3  # the same on Linux and macOS
_HAS_MADVISE = not sys.platform.startswith("win")


@_nb_intrinsic
def madvise_willneed(typingctx, address, length):
    """Ask the system to start reading ``length`` bytes from the page-aligned
    ``address`` of a memory-mapped file (``madvise(MADV_WILLNEED)``), without
    waiting for them. Does nothing on Windows."""
    if not isinstance(address, _nb_types.Integer) or not isinstance(
        length, _nb_types.Integer
    ):
        return None

    def codegen(context, builder, sig, args):
        from numba.core import cgutils

        if _HAS_MADVISE:
            int8_pointer = _llvm_ir.IntType(8).as_pointer()
            size_type = context.get_value_type(_nb_types.uintp)
            int32 = _llvm_ir.IntType(32)
            function_type = _llvm_ir.FunctionType(
                int32, [int8_pointer, size_type, int32]
            )
            madvise = cgutils.get_or_insert_function(
                builder.module, function_type, "madvise"
            )
            pointer = builder.inttoptr(
                context.cast(builder, args[0], sig.args[0], _nb_types.uintp),
                int8_pointer,
            )
            size = context.cast(builder, args[1], sig.args[1], _nb_types.uintp)
            builder.call(madvise, [pointer, size, int32(MADV_WILLNEED)])
        return context.get_dummy_value()

    return _nb_types.void(address, length), codegen


@numba.njit(inline="always")
def advise_rows(array, row, n_rows, page_size):
    """``madvise_willneed`` the pages of ``array[row:row + n_rows]`` (a C array
    whose rows are ``array.strides[0]`` bytes apart)."""
    row_bytes = array.strides[0]
    start = array.ctypes.data + row * row_bytes
    page = start - start % page_size
    madvise_willneed(page, start + n_rows * row_bytes - page)


@_nb_intrinsic
def prefetch_item(typingctx, data, index):
    """Hint the CPU to fetch the cache line holding ``data[index]`` (1-D C array)."""
    if not isinstance(data, _nb_types.Array) or data.ndim != 1:
        return None

    def codegen(context, builder, sig, args):
        from numba.core import cgutils

        array_type = sig.args[0]
        array = context.make_array(array_type)(context, builder, args[0])
        i = context.cast(builder, args[1], sig.args[1], _nb_types.intp)
        pointer = cgutils.get_item_pointer(
            context, builder, array_type, array, [i], wraparound=False
        )
        _emit_prefetch(context, builder, pointer)
        return context.get_dummy_value()

    return _nb_types.void(data, index), codegen


@numba.njit(inline="always")
def prefetch_row(data, row, n_lines):
    """Prefetch up to ``n_lines`` 64-byte cache lines of ``data[row]``."""
    step = max(1, 64 // data.itemsize)
    n_columns = data.shape[1]
    end = min(n_columns, n_lines * step)
    for col in range(0, end, step):
        prefetch_element(data, row, col)
    if end == n_columns and n_columns > 0:
        # Rows need not start on a cache line, so the last element may sit on
        # one more line than the stride covers.
        prefetch_element(data, row, n_columns - 1)


@numba.njit("void(i8[:], i8)", cache=True)
def seed(rng_state, seed):
    """Seed the random number generator with a given seed."""
    rng_state.fill(seed + 0xFFFF)


@numba.njit("i4(i8[:])", cache=True)
def tau_rand_int(state):
    """A fast (pseudo)-random number generator.

    Parameters
    ----------
    state: array of int64, shape (3,)
        The internal state of the rng

    Returns
    -------
    A (pseudo)-random int32 value
    """
    state[0] = (((state[0] & 4294967294) << 12) & 0xFFFFFFFF) ^ (
        (((state[0] << 13) & 0xFFFFFFFF) ^ state[0]) >> 19
    )
    state[1] = (((state[1] & 4294967288) << 4) & 0xFFFFFFFF) ^ (
        (((state[1] << 2) & 0xFFFFFFFF) ^ state[1]) >> 25
    )
    state[2] = (((state[2] & 4294967280) << 17) & 0xFFFFFFFF) ^ (
        (((state[2] << 3) & 0xFFFFFFFF) ^ state[2]) >> 11
    )

    return state[0] ^ state[1] ^ state[2]


@numba.njit(inline="always", cache=True)
def _splitmix64(x, v):
    x = x ^ np.uint64(v)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@numba.njit(inline="always", cache=True)
def hash_uniform(seed, a, b, c):
    """A stateless uniform float in [0, 1) derived from (seed, a, b, c).

    Unlike tau_rand there is no shared state, so it can be used from parallel
    loops and gives the same result for any number of threads.
    """
    x = _splitmix64(np.uint64(seed), a)
    x = _splitmix64(x, b)
    x = _splitmix64(x, c)
    return np.float64(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@numba.njit("f4(i8[:])", cache=True)
def tau_rand(state):
    """A fast (pseudo)-random number generator for floats in the range [0,1]

    Parameters
    ----------
    state: array of int64, shape (3,)
        The internal state of the rng

    Returns
    -------
    A (pseudo)-random float32 in the interval [0, 1]
    """
    integer = tau_rand_int(state)
    return abs(float(integer) / 0x7FFFFFFF)


@numba.njit(
    [
        "f4(f4[::1])",
        numba.types.float32(
            numba.types.Array(numba.types.float32, 1, "C", readonly=True)
        ),
    ],
    locals={
        "dim": numba.types.intp,
        "i": numba.types.uint32,
        # "result": numba.types.float32, # This provides speed, but causes errors in corner cases
    },
    fastmath=True,
    cache=True,
)
def norm(vec):
    """Compute the (standard l2) norm of a vector.

    Parameters
    ----------
    vec: array of shape (dim,)

    Returns
    -------
    The l2 norm of vec.
    """
    result = 0.0
    dim = vec.shape[0]
    for i in range(dim):
        result += vec[i] * vec[i]
    return np.sqrt(result)


@numba.njit(cache=True)
def rejection_sample(n_samples, pool_size, rng_state):
    """Generate n_samples many integers from 0 to pool_size such that no
    integer is selected twice. The duplication constraint is achieved via
    rejection sampling.

    Parameters
    ----------
    n_samples: int
        The number of random samples to select from the pool

    pool_size: int
        The size of the total pool of candidates to sample from

    rng_state: array of int64, shape (3,)
        Internal state of the random number generator

    Returns
    -------
    sample: array of shape(n_samples,)
        The ``n_samples`` randomly selected elements from the pool.
    """
    result = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        reject_sample = True
        j = 0
        while reject_sample:
            j = tau_rand_int(rng_state) % pool_size
            for k in range(i):
                if j == result[k]:
                    break
            else:
                reject_sample = False
        result[i] = j
    return result


@numba.njit(cache=True)
def make_heap(n_points, size):
    """Constructor for the numba enabled heap objects. The heaps are used
    for approximate nearest neighbor search, maintaining a list of potential
    neighbors sorted by their distance. We also flag if potential neighbors
    are newly added to the list or not. Internally this is stored as
    a single ndarray; the first axis determines whether we are looking at the
    array of candidate graph_indices, the array of distances, or the flag array for
    whether elements are new or not. Each of these arrays are of shape
    (``n_points``, ``size``)

    Parameters
    ----------
    n_points: int
        The number of graph_data points to track in the heap.

    size: int
        The number of items to keep on the heap for each graph_data point.

    Returns
    -------
    heap: An ndarray suitable for passing to other numba enabled heap functions.
    """
    indices = np.full((int(n_points), int(size)), -1, dtype=np.int32)
    distances = np.full((int(n_points), int(size)), np.inf, dtype=np.float32)
    flags = np.zeros((int(n_points), int(size)), dtype=np.uint8)
    result = (indices, distances, flags)

    return result


# Sentinel value for empty/uninitialized graphs
EMPTY_GRAPH = make_heap(1, 1)


@numba.njit(cache=True)
def siftdown(heap1, heap2, elt):
    """Restore the heap property for a heap with an out of place element
    at position ``elt``. This works with a heap pair where heap1 carries
    the weights and heap2 holds the corresponding elements."""
    while elt * 2 + 1 < heap1.shape[0]:
        left_child = elt * 2 + 1
        right_child = left_child + 1
        swap = elt

        if heap1[swap] < heap1[left_child]:
            swap = left_child

        if right_child < heap1.shape[0] and heap1[swap] < heap1[right_child]:
            swap = right_child

        if swap == elt:
            break
        else:
            heap1[elt], heap1[swap] = heap1[swap], heap1[elt]
            heap2[elt], heap2[swap] = heap2[swap], heap2[elt]
            elt = swap


@numba.njit(parallel=True, cache=True)
def deheap_sort(indices, distances):
    """Given two arrays representing a heap (indices and distances), reorder the
     arrays by increasing distance. This is effectively just the second half of
     heap sort (the first half not being required since we already have the
     graph_data in a heap).

     Note that this is done in-place.

    Parameters
    ----------
    indices : array of shape (n_samples, n_neighbors)
        The graph indices to sort by distance.
    distances : array of shape (n_samples, n_neighbors)
        The corresponding edge distance.

    Returns
    -------
    indices, distances: arrays of shape (n_samples, n_neighbors)
        The indices and distances sorted by increasing distance.
    """
    for i in numba.prange(indices.shape[0]):
        # starting from the end of the array and moving back
        for j in range(indices.shape[1] - 1, 0, -1):
            indices[i, 0], indices[i, j] = indices[i, j], indices[i, 0]
            distances[i, 0], distances[i, j] = distances[i, j], distances[i, 0]

            siftdown(distances[i, :j], indices[i, :j], 0)

    return indices, distances


@numba.njit(parallel=True, locals={"idx": numba.types.int64}, cache=False)
def new_build_candidates(current_graph, max_candidates, rng_state, n_threads):
    """Build a heap of candidate neighbors for nearest neighbor descent. For
    each vertex the candidate neighbors are any current neighbors, and any
    vertices that have the vertex as one of their nearest neighbors.

    Parameters
    ----------
    current_graph: heap
        The current state of the graph for nearest neighbor descent.

    max_candidates: int
        The maximum number of new candidate neighbors.

    rng_state: array of int64, shape (3,)
        The internal state of the rng

    Returns
    -------
    candidate_neighbors: A heap with an array of (randomly sorted) candidate
    neighbors for each vertex in the graph.
    """
    current_indices = current_graph[0]
    current_flags = current_graph[2]

    n_vertices = current_indices.shape[0]
    n_neighbors = current_indices.shape[1]

    new_candidate_indices = np.full((n_vertices, max_candidates), -1, dtype=np.int32)
    new_candidate_priority = np.full(
        (n_vertices, max_candidates), np.inf, dtype=np.float32
    )

    old_candidate_indices = np.full((n_vertices, max_candidates), -1, dtype=np.int32)
    old_candidate_priority = np.full(
        (n_vertices, max_candidates), np.inf, dtype=np.float32
    )

    block_size = n_vertices // n_threads + 1

    for n in numba.prange(n_threads):
        local_rng_state = rng_state + n
        block_start = n * block_size
        block_end = min(block_start + block_size, n_vertices)

        for i in range(n_vertices):
            for j in range(n_neighbors):
                idx = current_indices[i, j]

                if idx >= 0 and (
                    (i >= block_start and i < block_end)
                    or (idx >= block_start and idx < block_end)
                ):
                    isn = current_flags[i, j]
                    d = tau_rand(local_rng_state)

                    if isn:
                        if i >= block_start and i < block_end:
                            checked_heap_push(
                                new_candidate_priority[i],
                                new_candidate_indices[i],
                                d,
                                idx,
                            )
                        if idx >= block_start and idx < block_end:
                            checked_heap_push(
                                new_candidate_priority[idx],
                                new_candidate_indices[idx],
                                d,
                                i,
                            )
                    else:
                        if i >= block_start and i < block_end:
                            checked_heap_push(
                                old_candidate_priority[i],
                                old_candidate_indices[i],
                                d,
                                idx,
                            )
                        if idx >= block_start and idx < block_end:
                            checked_heap_push(
                                old_candidate_priority[idx],
                                old_candidate_indices[idx],
                                d,
                                i,
                            )

    indices = current_graph[0]
    flags = current_graph[2]

    for i in numba.prange(n_vertices):
        for j in range(n_neighbors):
            idx = indices[i, j]

            for k in range(max_candidates):
                if new_candidate_indices[i, k] == idx:
                    flags[i, j] = 0
                    break

    return new_candidate_indices, old_candidate_indices


@numba.njit("b1(u1[::1],i4)", cache=True)
def has_been_visited(table, candidate):
    loc = candidate >> 3
    mask = 1 << (candidate & 7)
    return table[loc] & mask


@numba.njit("void(u1[::1],i4)", cache=True)
def mark_visited(table, candidate):
    loc = candidate >> 3
    mask = 1 << (candidate & 7)
    table[loc] |= mask
    return


@numba.njit("b1(u1[::1],i4)", cache=True)
def check_and_mark_visited(table, candidate):
    """Check if candidate was visited and mark it as visited in one operation.

    Returns True if the candidate was already visited, False otherwise.
    More efficient than separate has_been_visited + mark_visited calls.
    """
    loc = candidate >> 3
    mask = numba.uint8(1 << (candidate & 7))
    was_visited = table[loc] & mask
    table[loc] |= mask
    return was_visited


@numba.njit(
    "i4(f4[::1],i4[::1],f4,i4)",
    fastmath=True,
    locals={
        "size": numba.types.intp,
        "i": numba.types.uint16,
        "ic1": numba.types.uint16,
        "ic2": numba.types.uint16,
        "i_swap": numba.types.uint16,
    },
    cache=True,
)
def simple_heap_push(priorities, indices, p, n):
    if p >= priorities[0]:
        return 0

    size = priorities.shape[0]

    # insert val at position zero
    priorities[0] = p
    indices[0] = n

    # descend the heap, swapping values until the max heap criterion is met
    i = 0
    while True:
        ic1 = 2 * i + 1
        ic2 = ic1 + 1

        if ic1 >= size:
            break
        elif ic2 >= size:
            if priorities[ic1] > p:
                i_swap = ic1
            else:
                break
        elif priorities[ic1] >= priorities[ic2]:
            if p < priorities[ic1]:
                i_swap = ic1
            else:
                break
        else:
            if p < priorities[ic2]:
                i_swap = ic2
            else:
                break

        priorities[i] = priorities[i_swap]
        indices[i] = indices[i_swap]

        i = i_swap

    priorities[i] = p
    indices[i] = n

    return 1


@numba.njit(
    "i4(f4[::1],i4[::1],f4,i4)",
    fastmath=True,
    locals={
        "size": numba.types.intp,
        "i": numba.types.uint16,
        "ic1": numba.types.uint16,
        "ic2": numba.types.uint16,
        "i_swap": numba.types.uint16,
    },
    cache=True,
)
def checked_heap_push(priorities, indices, p, n):
    if p >= priorities[0]:
        return 0

    size = priorities.shape[0]

    # break if we already have this element. For wider heaps this is written as a
    # branch-free reduction (no early exit) so that LLVM can vectorise the scan.
    if size >= 16:
        found = False
        for j in range(size):
            found |= indices[j] == n
        if found:
            return 0
    else:
        for j in range(size):
            if n == indices[j]:
                return 0

    # insert val at position zero
    priorities[0] = p
    indices[0] = n

    # descend the heap, swapping values until the max heap criterion is met
    i = 0
    while True:
        ic1 = 2 * i + 1
        ic2 = ic1 + 1

        if ic1 >= size:
            break
        elif ic2 >= size:
            if priorities[ic1] > p:
                i_swap = ic1
            else:
                break
        elif priorities[ic1] >= priorities[ic2]:
            if p < priorities[ic1]:
                i_swap = ic1
            else:
                break
        else:
            if p < priorities[ic2]:
                i_swap = ic2
            else:
                break

        priorities[i] = priorities[i_swap]
        indices[i] = indices[i_swap]

        i = i_swap

    priorities[i] = p
    indices[i] = n

    return 1


@numba.njit(
    "i4(f4[::1],i4[::1],u1[::1],f4,i4,u1)",
    fastmath=True,
    locals={
        "size": numba.types.intp,
        "i": numba.types.uint16,
        "ic1": numba.types.uint16,
        "ic2": numba.types.uint16,
        "i_swap": numba.types.uint16,
    },
    cache=True,
)
def checked_flagged_heap_push(priorities, indices, flags, p, n, f):
    if p >= priorities[0]:
        return 0

    size = priorities.shape[0]

    # break if we already have this element. For wider heaps this is written as a
    # branch-free reduction (no early exit) so that LLVM can vectorise the scan.
    if size >= 16:
        found = False
        for j in range(size):
            found |= indices[j] == n
        if found:
            return 0
    else:
        for j in range(size):
            if n == indices[j]:
                return 0

    # insert val at position zero
    priorities[0] = p
    indices[0] = n
    flags[0] = f

    # descend the heap, swapping values until the max heap criterion is met
    i = 0
    while True:
        ic1 = 2 * i + 1
        ic2 = ic1 + 1

        if ic1 >= size:
            break
        elif ic2 >= size:
            if priorities[ic1] > p:
                i_swap = ic1
            else:
                break
        elif priorities[ic1] >= priorities[ic2]:
            if p < priorities[ic1]:
                i_swap = ic1
            else:
                break
        else:
            if p < priorities[ic2]:
                i_swap = ic2
            else:
                break

        priorities[i] = priorities[i_swap]
        indices[i] = indices[i_swap]
        flags[i] = flags[i_swap]

        i = i_swap

    priorities[i] = p
    indices[i] = n
    flags[i] = f

    return 1


@numba.njit(inline="always")
def _push_candidate(priorities, indices, row, d, n):
    checked_heap_push(priorities[row], indices[row], d, n)


# A point can be a new candidate of many vertices in one iteration (it was
# just inserted into many heaps: hubs, dense clusters). Each local join it is
# in then pairs it with much the same points, so most of those distance
# computations repeat pairs joined elsewhere in the same iteration (36-51% of
# local-join pairs on VIBE data). Candidate building therefore keeps each
# new-candidate occurrence of point b with probability
# min(1, cap / occurrences[b]), with cap = CANDIDATE_CAP_MULTIPLIER *
# max_candidates; the freed reservoir slots go to other candidates, which
# diversifies the joins. Dropped occurrences lose their new flag like sampled
# ones (deferring them instead only stretches convergence over more
# iterations). On VIBE data this gives equal or better graph recall with
# 5-30% fewer local-join pairs.
CANDIDATE_CAP_MULTIPLIER = 1.5


@numba.njit(inline="always")
def _keep_candidate(a, b, occurrences, cap, seed):
    """Whether point b enters vertex a's new candidates under the cap (hashed)."""
    occ = occurrences[b]
    if occ <= cap:
        return True
    x = (
        (np.uint64(a) * np.uint64(0x9E3779B97F4A7C15))
        ^ (np.uint64(b) * np.uint64(0xC2B2AE3D27D4EB4F))
        ^ np.uint64(seed)
    )
    x ^= x >> np.uint64(31)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(29)
    u = np.float64(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u * occ < cap


# Degree weighting (lmcinnes/rinnd#10): each round, estimate in-degrees from
# one heap row in every 2**DEGREE_SAMPLE_BITS (at a rotating offset) and give
# a candidate the sampling priority draw * (2 + count) (smaller wins), so
# points that few others list get more chances to join local joins. In rounds
# DEGREE_FILTER_ROUNDS an old candidate is also dropped from a vertex's join
# when its own new candidates largely cover the vertex's new candidates
# (see prune_old_candidates).
DEGREE_SAMPLE_BITS = 3
DEGREE_FILTER_ROUNDS = (2, 3)
# 56 sketch bins and the popcount in the top byte of one uint64
SKETCH_BINS = 56
# Drop when the sketches overlap by this many quarter bits beyond chance.
SKETCH_EXCESS_QUARTER_BITS = 12


@numba.njit(inline="always")
def _mix32(x):
    x = np.uint32(x)
    return np.uint32((x ^ (x >> np.uint32(16))) * np.uint32(0x9E3779B1))


@numba.njit(cache=True)
def sample_in_degree_counts(indices, round_number, counts):
    """counts[q]: how many sampled heap rows list q (saturating at 255)."""
    n, width = indices.shape
    counts[:] = 0
    bits = DEGREE_SAMPLE_BITS
    salt = np.uint32(np.uint32(round_number) * np.uint32(0x85EBCA6B))
    for block in range((n + (1 << bits) - 1) >> bits):
        h = np.uint32((np.uint32(block) ^ salt) * np.uint32(0x9E3779B1))
        row = (block << bits) + np.int64(h >> np.uint32(32 - bits))
        if row >= n:
            continue
        for j in range(width):
            q = indices[row, j]
            if q >= 0 and counts[q] < 255:
                counts[q] += 1


@numba.njit(inline="always")
def _sketch_bit(v):
    return np.uint64(1) << np.uint64(
        (np.uint64(_mix32(v)) * np.uint64(SKETCH_BINS)) >> np.uint64(32)
    )


@numba.njit(parallel=True, cache=True)
def prune_old_candidates(new_candidates, old_candidates, sketches):
    """Drop old candidates q of vertex h that are new candidates of h, or
    whose new candidates cover h's beyond chance (a 56-bin sketch overlap,
    corrected for the expected overlap of random sets): joining q with h's
    new candidates would mostly repeat pairs q's own join makes. Kept entries
    move to the front of each old list, in order."""
    n, width = new_candidates.shape
    low = (np.uint64(1) << np.uint64(SKETCH_BINS)) - np.uint64(1)
    for h in numba.prange(n):
        bits = np.uint64(0)
        for j in range(width):
            v = new_candidates[h, j]
            if v >= 0:
                bits |= _sketch_bit(v)
        count = np.uint64(0)
        x = bits
        while x:
            x &= x - np.uint64(1)
            count += np.uint64(1)
        sketches[h] = bits | (count << np.uint64(SKETCH_BINS))
    threshold = np.uint64(SKETCH_EXCESS_QUARTER_BITS * (SKETCH_BINS // 4))
    for h in numba.prange(n):
        context = sketches[h] & low
        count = sketches[h] >> np.uint64(SKETCH_BINS)
        if count == 0:
            continue
        kept = 0
        for j in range(old_candidates.shape[1]):
            q = old_candidates[h, j]
            if q < 0:
                continue
            packed = sketches[q]
            x = context & packed & low
            overlap = np.uint64(0)
            while x:
                x &= x - np.uint64(1)
                overlap += np.uint64(1)
            covered = overlap * np.uint64(SKETCH_BINS) >= threshold + count * (
                packed >> np.uint64(SKETCH_BINS)
            )
            duplicate = False
            if context & _sketch_bit(q):
                for t in range(width):
                    if new_candidates[h, t] == q:
                        duplicate = True
                        break
            if not (covered or duplicate):
                old_candidates[h, kept] = q
                kept += 1
        for j in range(kept, old_candidates.shape[1]):
            old_candidates[h, j] = -1


@numba.njit(parallel=True, locals={"idx": numba.types.int64, "owner": numba.types.int64})
def count_new_occurrences(current_indices, current_flags, n_threads, occurrences,
                          reverse_dst, bucket_bounds):
    """occurrences[b]: how many new-candidate lists b could enter this iteration,
    i.e. new entries listing b (forward) plus new entries in b's own row
    (reverse). Cross-block counts go through the same owner buckets as
    :func:`build_candidates_owner`'s reverse edges."""
    n_vertices, n_neighbors = current_indices.shape
    block_size = n_vertices // n_threads + 1
    for t in numba.prange(n_threads):
        for b in range(n_threads + 1):
            bucket_bounds[t, b] = 0
        for i in range(t * block_size, min((t + 1) * block_size, n_vertices)):
            c = 0
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if idx >= 0 and current_flags[i, j] == 1:
                    c += 1
                    owner = idx // block_size
                    if owner != t:
                        bucket_bounds[t, owner + 1] += 1
            occurrences[i] = c
    total = 0
    for t in range(n_threads):
        for b in range(n_threads):
            count = bucket_bounds[t, b + 1]
            bucket_bounds[t, b] = total
            total += count
        bucket_bounds[t, n_threads] = total
    for t in numba.prange(n_threads):
        cursor = bucket_bounds[t, :n_threads].copy()
        for i in range(t * block_size, min((t + 1) * block_size, n_vertices)):
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if idx >= 0 and current_flags[i, j] == 1:
                    owner = idx // block_size
                    if owner != t:
                        k = cursor[owner]
                        reverse_dst[k] = idx
                        cursor[owner] = k + 1
    # owners add the forward counts: local ones by a scan of their own rows,
    # cross-block ones from their buckets
    for b in numba.prange(n_threads):
        lo = b * block_size
        hi = min((b + 1) * block_size, n_vertices)
        for i in range(lo, hi):
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if idx >= lo and idx < hi and current_flags[i, j] == 1:
                    occurrences[idx] += 1
        for t in range(n_threads):
            for k in range(bucket_bounds[t, b], bucket_bounds[t, b + 1]):
                occurrences[reverse_dst[k]] += 1


@numba.njit(
    parallel=True,
    cache=True,
    locals={"idx": numba.types.int64, "owner": numba.types.int64, "k": numba.types.int64},
)
def build_candidates_owner(
    current_graph,
    max_candidates,
    rng_state,
    n_threads,
    new_candidate_indices,
    new_candidate_priority,
    old_candidate_indices,
    old_candidate_priority,
    active,
    reverse_dst,
    reverse_src,
    bucket_bounds,
    cap=0.0,
    seed=0,
    single_pass=False,
    degree_counts=None,
):
    """Owner-computes candidate construction with an active set.

    Each thread scans only the rows of its own vertex block. Forward edges and
    reverse edges whose endpoint is in the same block are pushed directly;
    other reverse edges are counting-sorted into buckets addressed to the
    owning thread, which drains them in a second parallel pass. Per-thread work
    is therefore O(n_vertices * n_neighbors / n_threads), rather than a scan of
    the whole graph per thread.

    New candidates are built first. Old candidates are then built only for
    vertices that received at least one new candidate, since the local join
    never reads the old list of a vertex with no new candidates. The candidate
    arrays are a workspace reused across calls; only rows written by the
    previous call (``active``) are reset. On the first call the workspace must
    be (-1, inf) and ``active`` all ones.

    ``reverse_dst`` and ``reverse_src`` need room for n_vertices * n_neighbors
    entries; ``bucket_bounds`` has shape (n_threads, n_threads + 1).

    With ``cap > 0`` each new-candidate occurrence is subject to
    :func:`_keep_candidate` (see ``CANDIDATE_CAP_MULTIPLIER``), hashed with
    ``seed``, which callers should vary between iterations.

    With ``single_pass`` (from lmcinnes/rinnd#10) every new edge gets this one
    round as a new candidate: afterwards all flags are cleared, rather than
    only those of the sampled edges, so missed edges are not retried. A
    reverse offer takes priority ``(1 - u) / 2`` from its edge's forward draw
    ``u`` (smaller wins), so an edge with a weak forward offer gets a strong
    reverse one; this favours points that few others nominate.

    With ``degree_counts`` (see :func:`sample_in_degree_counts`) a candidate
    c's priority is scaled by ``2 + degree_counts[c]``, favouring points with
    few incoming edges.
    """
    current_indices = current_graph[0]
    current_flags = current_graph[2]
    n_vertices = current_indices.shape[0]
    n_neighbors = current_indices.shape[1]
    block_size = n_vertices // n_threads + 1
    capped = cap > 0.0
    weighted = degree_counts is not None
    occurrences = np.zeros(n_vertices if capped else 1, dtype=np.int32)
    # reverse offers' priorities, carried through the buckets in single-pass mode
    reverse_priority = np.empty(n_vertices * n_neighbors if single_pass else 1,
                                dtype=np.float32)
    if capped:
        count_new_occurrences(
            current_indices, current_flags, n_threads, occurrences, reverse_dst,
            bucket_bounds,
        )

    for i in numba.prange(n_vertices):
        if active[i]:
            for k in range(max_candidates):
                new_candidate_indices[i, k] = -1
                new_candidate_priority[i, k] = np.inf
                old_candidate_indices[i, k] = -1
                old_candidate_priority[i, k] = np.inf

    # Whether each thread's rows hold any old edge. A freshly initialised
    # graph has none, and then the old-candidate phase is skipped (it only
    # draws from copies of rng_state, so skipping it changes nothing else).
    has_old = np.zeros(n_threads, dtype=np.uint8)

    for phase in range(2):
        # phase 0 gathers new candidates (flag 1); phase 1 gathers old ones (flag 0)
        # for active vertices only.
        want_flag = 1 - phase
        if phase == 1 and not np.any(has_old):
            break
        if phase == 0:
            cand_idx = new_candidate_indices
            cand_pri = new_candidate_priority
        else:
            cand_idx = old_candidate_indices
            cand_pri = old_candidate_priority

        # 1. count cross-block reverse edges per destination block
        for t in numba.prange(n_threads):
            for b in range(n_threads + 1):
                bucket_bounds[t, b] = 0
            row_start = t * block_size
            row_end = min(row_start + block_size, n_vertices)
            # A thread-local flag: writing has_old[t] per edge would share
            # cache lines between threads.
            found_old = False
            for i in range(row_start, row_end):
                for j in range(n_neighbors):
                    idx = current_indices[i, j]
                    if phase == 0 and idx >= 0 and current_flags[i, j] == 0:
                        found_old = True
                    if idx >= 0 and current_flags[i, j] == want_flag:
                        owner = idx // block_size
                        if owner != t and (phase == 0 or active[idx]):
                            if (
                                phase == 1
                                or not capped
                                or _keep_candidate(idx, i, occurrences, cap, seed)
                            ):
                                bucket_bounds[t, owner + 1] += 1
            if found_old:
                has_old[t] = 1

        # 2. prefix sum: bucket (t, b) occupies bucket_bounds[t, b]:bucket_bounds[t, b + 1]
        total = 0
        for t in range(n_threads):
            for b in range(n_threads):
                count = bucket_bounds[t, b + 1]
                bucket_bounds[t, b] = total
                total += count
            bucket_bounds[t, n_threads] = total

        # 3. scan own rows: push local edges, scatter cross-block reverse edges
        for t in numba.prange(n_threads):
            local_rng_state = rng_state + (phase * n_threads + t)
            cursor = bucket_bounds[t, :n_threads].copy()
            row_start = t * block_size
            row_end = min(row_start + block_size, n_vertices)
            for i in range(row_start, row_end):
                for j in range(n_neighbors):
                    idx = current_indices[i, j]
                    if idx < 0 or current_flags[i, j] != want_flag:
                        continue
                    forward = np.float32(0.0)
                    if single_pass:
                        forward = tau_rand(local_rng_state)
                    if phase == 1:
                        if active[i]:
                            d = forward if single_pass else tau_rand(local_rng_state)
                            if weighted:
                                d *= np.float32(2.0) + np.float32(degree_counts[idx])
                            _push_candidate(cand_pri, cand_idx, i, d, idx)
                    elif not capped or _keep_candidate(i, idx, occurrences, cap, seed):
                        d = forward if single_pass else tau_rand(local_rng_state)
                        if weighted:
                            d *= np.float32(2.0) + np.float32(degree_counts[idx])
                        _push_candidate(cand_pri, cand_idx, i, d, idx)
                    if phase == 0 and capped and not _keep_candidate(
                        idx, i, occurrences, cap, seed
                    ):
                        continue
                    if phase == 0 or active[idx]:
                        owner = idx // block_size
                        if owner == t:
                            if single_pass:
                                d = (np.float32(1.0) - forward) * np.float32(0.5)
                            else:
                                d = tau_rand(local_rng_state)
                            if weighted:
                                d *= np.float32(2.0) + np.float32(degree_counts[i])
                            _push_candidate(cand_pri, cand_idx, idx, d, i)
                        else:
                            k = cursor[owner]
                            reverse_dst[k] = idx
                            reverse_src[k] = i
                            if single_pass:
                                reverse_priority[k] = (np.float32(1.0) - forward) * np.float32(0.5)
                            cursor[owner] = k + 1

        # 4. each owner drains the buckets addressed to it, in producer order
        for b in numba.prange(n_threads):
            local_rng_state = rng_state + ((2 + phase) * n_threads + b)
            for t in range(n_threads):
                end = bucket_bounds[t, b + 1]
                for k in range(bucket_bounds[t, b], end):
                    if single_pass:
                        d = reverse_priority[k]
                    else:
                        d = tau_rand(local_rng_state)
                    if weighted:
                        d *= np.float32(2.0) + np.float32(degree_counts[reverse_src[k]])
                    _push_candidate(cand_pri, cand_idx, reverse_dst[k], d, reverse_src[k])

        if phase == 0:
            for i in numba.prange(n_vertices):
                has_new = 0
                for k in range(max_candidates):
                    if new_candidate_indices[i, k] >= 0:
                        has_new = 1
                active[i] = has_new

    for i in numba.prange(n_vertices):
        if single_pass:
            # every new edge has had its round
            for j in range(n_neighbors):
                current_flags[i, j] = 0
            continue
        if active[i]:
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                for k in range(max_candidates):
                    if new_candidate_indices[i, k] == idx:
                        current_flags[i, j] = 0
                        break
        if capped:
            # occurrences dropped by the cap are not retried later
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if (
                    idx >= 0
                    and current_flags[i, j] == 1
                    and not _keep_candidate(i, idx, occurrences, cap, seed)
                ):
                    current_flags[i, j] = 0

    return new_candidate_indices, old_candidate_indices


@numba.njit(
    parallel=True,
    locals={
        "dist_thresh_p": numba.float32,
        "dist_thresh_q": numba.float32,
        "p": numba.int32,
        "q": numba.int32,
        "d": numba.float32,
        "max_updates": numba.int32,
        "max_threshold": numba.float32,
    },
    cache=False,
    fastmath=True,
)
def generate_graph_update_array(
    update_array,
    n_updates_per_thread,
    new_candidate_block,
    old_candidate_block,
    current_graph,
    data,
    dist,
    n_threads,
):
    """Generate graph updates into a pre-allocated array.

    This is more efficient than generating lists of tuples because:
    1. No dynamic memory allocation during the parallel loop
    2. Better cache locality with contiguous array storage
    3. Each thread writes to its own section of the array

    Parameters
    ----------
    update_array : ndarray of shape (n_threads, max_updates_per_thread, 3)
        Pre-allocated array to store updates. Each row stores (p, q, d).

    n_updates_per_thread : ndarray of shape (n_threads,)
        Output array to store the number of updates generated by each thread.

    new_candidate_block : ndarray of shape (block_size, max_candidates)
        New candidate indices for this block.

    old_candidate_block : ndarray of shape (block_size, max_candidates)
        Old candidate indices for this block.

    current_graph : tuple of (indices, distances, flags)
        The current graph heap. distances[:, 0] gives max heap distance per vertex.

    data : ndarray of shape (n_vertices, n_features)
        The data points.

    dist : callable
        Distance function.

    n_threads : int
        Number of threads to use.
    """
    heap_distances = current_graph[1]
    block_size = new_candidate_block.shape[0]
    max_new_candidates = new_candidate_block.shape[1]
    max_old_candidates = old_candidate_block.shape[1]
    rows_per_thread = (block_size // n_threads) + 1

    for t in numba.prange(n_threads):
        idx = 0
        max_updates = update_array.shape[1]

        for r in range(rows_per_thread):
            i = t * rows_per_thread + r
            if i >= block_size or idx >= max_updates:
                break

            for j in range(max_new_candidates):
                if idx >= max_updates:
                    break

                p = new_candidate_block[i, j]
                if p < 0:
                    continue

                data_p = data[p]
                dist_thresh_p = heap_distances[p, 0]

                # Compare with other new candidates (start at j+1 to avoid self-loops)
                for k in range(j + 1, max_new_candidates):
                    if idx >= max_updates:
                        break

                    q = new_candidate_block[i, k]
                    if q < 0:
                        continue

                    d = dist(data_p, data[q])

                    dist_thresh_q = heap_distances[q, 0]
                    max_threshold = max(dist_thresh_p, dist_thresh_q)

                    if d <= max_threshold:
                        update_array[t, idx, 0] = int32_bits_as_float32(p)
                        update_array[t, idx, 1] = int32_bits_as_float32(q)
                        update_array[t, idx, 2] = d
                        idx += 1

                # Compare with old candidates
                for k in range(max_old_candidates):
                    if idx >= max_updates:
                        break

                    q = old_candidate_block[i, k]
                    if q < 0 or q == p:
                        continue

                    d = dist(data_p, data[q])
                    dist_thresh_q = heap_distances[q, 0]
                    max_threshold = max(dist_thresh_p, dist_thresh_q)

                    if d <= max_threshold:
                        update_array[t, idx, 0] = int32_bits_as_float32(p)
                        update_array[t, idx, 1] = int32_bits_as_float32(q)
                        update_array[t, idx, 2] = d
                        idx += 1

        n_updates_per_thread[t] = idx


@numba.njit(inline="always")
def decode_update(p_bits, q_bits):
    """(p, q, two_sided) of an update row.

    A two-sided update ``(p, q, d)`` is pushed into both heaps; a one-sided
    update is stored as ``(p, ~q, d)`` (a negative second id) and only goes
    into p's heap.
    """
    p = float32_bits_as_int32(p_bits)
    q = float32_bits_as_int32(q_bits)
    if q < 0:
        return p, ~q, False
    return p, q, True


@numba.njit(cache=True)
def leaf_tree_ranges(leaf_array, n_vertices):
    """Row ranges of ``leaf_array`` that each partition ``range(n_vertices)``.

    A forest's leaf array lists every point once per tree. When the rows split
    into consecutive trees like that, the points of a leaf are in no other
    leaf of its tree, so one thread can join a leaf and write both directions
    straight into the heaps of its points: there is nothing to buffer, sort or
    apply, and each heap still sees its pushes in leaf order. Each row is read
    up to its first negative entry. Returns an empty (0, 2) array if the rows
    do not split into whole trees (a duplicate within a tree, an id out of
    range, or a trailing partial tree), and callers then fall back to
    bucketed updates.
    """
    failed = np.empty((0, 2), dtype=np.int64)
    if n_vertices <= 0:
        return failed
    # Alternate the mark between trees: a complete tree sets every entry.
    seen = np.zeros(n_vertices, dtype=np.int8)
    mark = np.int8(1)
    ranges = np.empty((leaf_array.shape[0], 2), dtype=np.int64)
    n_trees = 0
    start = 0
    count = 0
    for i in range(leaf_array.shape[0]):
        for j in range(leaf_array.shape[1]):
            v = leaf_array[i, j]
            if v < 0:
                break
            if v >= n_vertices or seen[v] == mark:
                return failed
            seen[v] = mark
            count += 1
        if count == n_vertices:
            ranges[n_trees, 0] = start
            ranges[n_trees, 1] = i + 1
            n_trees += 1
            start = i + 1
            count = 0
            mark = -mark
    if count != 0:
        return failed
    return ranges[:n_trees].copy()


# Graph updates are applied by the thread that owns the destination vertex.
# Ownership is dealt out in stripes of 2**OWNER_STRIPE_SHIFT consecutive
# vertices, hashed to threads, rather than one contiguous block per thread: on data whose order
# groups similar points (sorted by class, source or time) neighbours have
# nearby ids, and contiguous blocks would send most of a block of updates to
# one or two threads. Each vertex's updates are still applied in producer
# order, so the resulting graph does not depend on the ownership scheme.
OWNER_STRIPE_SHIFT = 6


@numba.njit(inline="always")
def vertex_owner(v, n_threads):
    """The thread that applies graph updates to vertex ``v``.

    Stripes are mapped to threads by a multiplicative hash and a
    multiply-shift range reduction, avoiding an integer division per update.
    """
    stripe = np.uint64(v) >> np.uint64(OWNER_STRIPE_SHIFT)
    h = (stripe * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    return np.intp((h * np.uint64(n_threads)) >> np.uint64(32))


@numba.njit(
    parallel=True,
    cache=True,
    locals={
        "p": numba.int32,
        "q": numba.int32,
        "d": numba.float32,
        "added": numba.uint8,
        "n": numba.uint32,
        "t": numba.uint32,
        "j": numba.uint32,
    },
)
def apply_graph_update_array(
    current_graph, update_array, n_updates_per_thread, n_threads
):
    """Apply graph updates from a pre-allocated array.

    Each thread only updates the vertices it owns (see :func:`vertex_owner`),
    avoiding the need for locking.

    Parameters
    ----------
    current_graph : tuple of (indices, distances, flags)
        The current nearest neighbor graph heap.

    update_array : ndarray of shape (n_threads, max_updates_per_thread, 3)
        Array of updates where each row is (p, q, d).

    n_updates_per_thread : ndarray of shape (n_threads,)
        Number of valid updates from each generating thread.

    n_threads : int
        Number of threads.

    Returns
    -------
    n_changes : int
        Total number of updates that modified the graph.
    """
    n_changes = 0
    priorities = current_graph[1]
    indices = current_graph[0]
    flags = current_graph[2]

    for n in numba.prange(n_threads):
        # Each thread scans all updates but only applies those
        # where p or q is a vertex it owns
        for t in range(n_threads):
            for j in range(n_updates_per_thread[t]):
                p, q, two_sided = decode_update(
                    update_array[t, j, 0], update_array[t, j, 1]
                )
                d = np.float32(update_array[t, j, 2])

                if vertex_owner(p, n_threads) == n:
                    added = checked_flagged_heap_push(
                        priorities[p], indices[p], flags[p], d, q, 1
                    )
                    n_changes += added

                if two_sided and vertex_owner(q, n_threads) == n:
                    added = checked_flagged_heap_push(
                        priorities[q], indices[q], flags[q], d, p, 1
                    )
                    n_changes += added

    return n_changes


@numba.njit(
    parallel=True,
    cache=True,
    locals={
        "p": numba.int32,
        "q": numba.int32,
        "bp": numba.intp,
        "bq": numba.intp,
    },
)
def sort_updates_by_block(
    update_array, n_updates_per_thread, sorted_updates, block_offsets, n_vertices, n_threads
):
    """Counting-sort each thread's updates by the thread owning their destination.

    Each producer thread ``t`` sorts its own updates into ``sorted_updates[t]`` so
    that the updates destined for vertices owned by thread ``b`` (see
    :func:`vertex_owner`) occupy the half-open range
    ``block_offsets[t, b]:block_offsets[t, b + 1]``. An update whose endpoints
    have different owners is written to both ranges; a one-sided update (see
    :func:`decode_update`) only to its target's. Producer order is kept
    within each range, so applying the ranges in thread order reproduces the
    exact push sequence of :func:`apply_graph_update_array`.

    ``sorted_updates`` must have room for twice the per-thread update capacity.
    """

    for t in numba.prange(n_threads):
        positions = np.zeros(n_threads + 1, dtype=np.int64)
        n_updates = n_updates_per_thread[t]

        for j in range(n_updates):
            p, q, two_sided = decode_update(update_array[t, j, 0], update_array[t, j, 1])
            if p < 0:
                continue
            bp = vertex_owner(p, n_threads)
            positions[bp + 1] += 1
            if two_sided:
                bq = vertex_owner(q, n_threads)
                if bq != bp:
                    positions[bq + 1] += 1

        for b in range(n_threads):
            positions[b + 1] += positions[b]
        for b in range(n_threads + 1):
            block_offsets[t, b] = positions[b]

        for j in range(n_updates):
            p, q, two_sided = decode_update(update_array[t, j, 0], update_array[t, j, 1])
            if p < 0:
                continue
            bp = vertex_owner(p, n_threads)
            k = positions[bp]
            sorted_updates[t, k, 0] = update_array[t, j, 0]
            sorted_updates[t, k, 1] = update_array[t, j, 1]
            sorted_updates[t, k, 2] = update_array[t, j, 2]
            positions[bp] = k + 1
            if not two_sided:
                continue
            bq = vertex_owner(q, n_threads)
            if bq != bp:
                k = positions[bq]
                sorted_updates[t, k, 0] = update_array[t, j, 0]
                sorted_updates[t, k, 1] = update_array[t, j, 1]
                sorted_updates[t, k, 2] = update_array[t, j, 2]
                positions[bq] = k + 1


@numba.njit(
    parallel=True,
    cache=True,
    locals={
        "p": numba.int32,
        "q": numba.int32,
        "d": numba.float32,
        "added": numba.uint8,
        "n": numba.uint32,
        "t": numba.uint32,
        "j": numba.intp,
    },
)
def apply_sorted_graph_update_array(current_graph, sorted_updates, block_offsets, n_threads):
    """Apply updates bucketed by :func:`sort_updates_by_block`.

    Each thread reads only the updates destined for vertices it owns, rather
    than scanning every update produced by every thread.
    """
    n_changes = 0
    priorities = current_graph[1]
    indices = current_graph[0]
    flags = current_graph[2]

    for n in numba.prange(n_threads):
        for t in range(n_threads):
            for j in range(block_offsets[t, n], block_offsets[t, n + 1]):
                p, q, two_sided = decode_update(
                    sorted_updates[t, j, 0], sorted_updates[t, j, 1]
                )
                d = np.float32(sorted_updates[t, j, 2])

                if vertex_owner(p, n_threads) == n:
                    added = checked_flagged_heap_push(
                        priorities[p], indices[p], flags[p], d, q, 1
                    )
                    n_changes += added

                if two_sided and vertex_owner(q, n_threads) == n:
                    added = checked_flagged_heap_push(
                        priorities[q], indices[q], flags[q], d, p, 1
                    )
                    n_changes += added

    return n_changes


@numba.njit(
    parallel=True,
    cache=False,
    fastmath=True,
    locals={
        "dist_thresh_p": numba.float32,
        "dist_thresh_q": numba.float32,
        "p": numba.int32,
        "q": numba.int32,
        "d": numba.float32,
        "max_updates": numba.int32,
        "max_threshold": numba.float32,
    },
)
def sparse_generate_graph_update_array(
    update_array,
    n_updates_per_thread,
    new_candidate_block,
    old_candidate_block,
    current_graph,
    inds,
    indptr,
    data,
    dist,
    n_threads,
):
    """Generate graph updates for sparse data into a pre-allocated array."""
    heap_distances = current_graph[1]
    block_size = new_candidate_block.shape[0]
    max_new_candidates = new_candidate_block.shape[1]
    max_old_candidates = old_candidate_block.shape[1]
    rows_per_thread = (block_size // n_threads) + 1

    for t in numba.prange(n_threads):
        idx = 0
        max_updates = update_array.shape[1]

        for r in range(rows_per_thread):
            i = t * rows_per_thread + r
            if i >= block_size or idx >= max_updates:
                break

            for j in range(max_new_candidates):
                if idx >= max_updates:
                    break

                p = new_candidate_block[i, j]
                if p < 0:
                    continue

                from_inds = inds[indptr[p] : indptr[p + 1]]
                from_data = data[indptr[p] : indptr[p + 1]]
                dist_thresh_p = heap_distances[p, 0]

                # Compare with other new candidates (start at j+1 to avoid self-loops)
                for k in range(j + 1, max_new_candidates):
                    if idx >= max_updates:
                        break

                    q = new_candidate_block[i, k]
                    if q < 0:
                        continue

                    to_inds = inds[indptr[q] : indptr[q + 1]]
                    to_data = data[indptr[q] : indptr[q + 1]]
                    d = dist(from_inds, from_data, to_inds, to_data)

                    dist_thresh_q = heap_distances[q, 0]
                    max_threshold = max(dist_thresh_p, dist_thresh_q)

                    if d <= max_threshold:
                        update_array[t, idx, 0] = int32_bits_as_float32(p)
                        update_array[t, idx, 1] = int32_bits_as_float32(q)
                        update_array[t, idx, 2] = d
                        idx += 1

                # Compare with old candidates
                for k in range(max_old_candidates):
                    if idx >= max_updates:
                        break

                    q = old_candidate_block[i, k]
                    if q < 0 or q == p:
                        continue

                    to_inds = inds[indptr[q] : indptr[q + 1]]
                    to_data = data[indptr[q] : indptr[q + 1]]
                    d = dist(from_inds, from_data, to_inds, to_data)

                    dist_thresh_q = heap_distances[q, 0]
                    max_threshold = max(dist_thresh_p, dist_thresh_q)

                    if d <= max_threshold:
                        update_array[t, idx, 0] = int32_bits_as_float32(p)
                        update_array[t, idx, 1] = int32_bits_as_float32(q)
                        update_array[t, idx, 2] = d
                        idx += 1

        n_updates_per_thread[t] = idx


@numba.njit(cache=False)
def initalize_heap_from_graph_indices(heap, graph_indices, data, metric):

    for i in range(graph_indices.shape[0]):
        for idx in range(graph_indices.shape[1]):
            j = graph_indices[i, idx]
            if j >= 0 and j != i:
                d = metric(data[i], data[j])
                checked_flagged_heap_push(heap[1][i], heap[0][i], heap[2][i], d, j, 1)

    return heap


@numba.njit(cache=True)
def initalize_heap_from_graph_indices_and_distances(
    heap, graph_indices, graph_distances
):
    for i in range(graph_indices.shape[0]):
        for idx in range(graph_indices.shape[1]):
            j = graph_indices[i, idx]
            if j >= 0 and j != i:
                d = graph_distances[i, idx]
                checked_flagged_heap_push(heap[1][i], heap[0][i], heap[2][i], d, j, 1)

    return heap


@numba.njit(parallel=True, cache=False)
def sparse_initalize_heap_from_graph_indices(
    heap, graph_indices, data_indptr, data_indices, data_vals, metric
):

    for i in numba.prange(graph_indices.shape[0]):
        for idx in range(graph_indices.shape[1]):
            j = graph_indices[i, idx]
            if j < 0 or j == i:
                continue
            ind1 = data_indices[data_indptr[i] : data_indptr[i + 1]]
            data1 = data_vals[data_indptr[i] : data_indptr[i + 1]]
            ind2 = data_indices[data_indptr[j] : data_indptr[j + 1]]
            data2 = data_vals[data_indptr[j] : data_indptr[j + 1]]
            d = metric(ind1, data1, ind2, data2)
            checked_flagged_heap_push(heap[1][i], heap[0][i], heap[2][i], d, j, 1)

    return heap


# Generates a timestamp for use in logging messages when verbose=True
def ts():
    return time.ctime(time.time())


# ---------------------------------------------------------------------------
# Finishing a dense query in one compiled call: sort each result heap (exactly
# as deheap_sort does), map indices back to the original data order, and write
# corrected distances into new arrays. This replaces three separately
# dispatched steps (deheap, fancy indexing, a numba-vectorized or numpy
# correction) and an extra copy on the per-query path.
# ---------------------------------------------------------------------------


@numba.njit(inline="always")
def _deheap_rows_inplace(indices, distances):
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1] - 1, 0, -1):
            indices[i, 0], indices[i, j] = indices[i, j], indices[i, 0]
            distances[i, 0], distances[i, j] = distances[i, j], distances[i, 0]
            siftdown(distances[i, :j], indices[i, :j], 0)


@numba.njit(cache=True)
def finish_query_no_correction(indices, distances, vertex_order):
    """deheap_sort, then vertex_order[indices] and a float32 copy of distances."""
    _deheap_rows_inplace(indices, distances)
    n, k = indices.shape
    out_indices = np.empty((n, k), dtype=vertex_order.dtype)
    out_distances = np.empty((n, k), dtype=np.float32)
    for i in range(n):
        for j in range(k):
            out_indices[i, j] = vertex_order[indices[i, j]]
            out_distances[i, j] = distances[i, j]
    return out_indices, out_distances


@numba.njit(cache=True)
def finish_query_sqrt(indices, distances, vertex_order):
    """As finish_query_no_correction, with distances square-rooted (float32)."""
    _deheap_rows_inplace(indices, distances)
    n, k = indices.shape
    out_indices = np.empty((n, k), dtype=vertex_order.dtype)
    out_distances = np.empty((n, k), dtype=np.float32)
    for i in range(n):
        for j in range(k):
            out_indices[i, j] = vertex_order[indices[i, j]]
            out_distances[i, j] = np.sqrt(distances[i, j])
    return out_indices, out_distances


@numba.njit(cache=True, fastmath=True)
def finish_query_alternative_cosine(indices, distances, vertex_order):
    """As finish_query_no_correction, with distances mapped by 1 - 2**-d clamped
    at 0 (float64, as correct_alternative_cosine returns)."""
    _deheap_rows_inplace(indices, distances)
    n, k = indices.shape
    out_indices = np.empty((n, k), dtype=vertex_order.dtype)
    out_distances = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        for j in range(k):
            out_indices[i, j] = vertex_order[indices[i, j]]
            out_distances[i, j] = max(
                0.0, 1.0 - pow(2.0, -np.float64(distances[i, j]))
            )
    return out_indices, out_distances


def l2_normalize_rows(X):
    """L2-normalise writable dense floating-point rows in place.

    Zero rows are left as zeros. Returns X without per-call validation.
    """
    norms = np.sqrt(np.einsum("ij,ij->i", X, X))
    norms[norms == 0.0] = 1.0
    X /= norms[:, np.newaxis]
    return X


# Row norms within this of 1 count as already normalised: float32 rows
# normalised by sklearn deviate by up to ~1e-6 (at 4096 features), while
# rows rounded through float16 deviate by ~2e-4, enough to cost graph recall.
UNIT_NORM_TOLERANCE = 1e-5


@numba.njit(parallel=True, fastmath=True, cache=True)
def _rows_are_unit_norm(X, tolerance, n_chunks):
    n = X.shape[0]
    chunk = (n + n_chunks - 1) // n_chunks
    failed = np.zeros(n_chunks, dtype=np.uint8)
    for c in numba.prange(n_chunks):
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            s = 0.0
            for j in range(X.shape[1]):
                s += np.float64(X[i, j]) * np.float64(X[i, j])
            if s > 0.0 and abs(np.sqrt(s) - 1.0) > tolerance:
                # Unnormalised data fails within a few rows of every chunk,
                # so the check costs next to nothing when it fails.
                failed[c] = 1
                break
    return failed.max() == 0


def rows_are_unit_norm(X, tolerance=UNIT_NORM_TOLERANCE):
    """Whether every non-zero row of dense ``X`` has L2 norm within ``tolerance``
    of 1 (a read-only parallel pass)."""
    if X.shape[0] == 0:
        return True
    return bool(_rows_are_unit_norm(X, tolerance, 4 * numba.get_num_threads()))


@numba.njit(parallel=True, fastmath=True, cache=True)
def l2_normalize_rows_into(X, out):
    """L2-normalise the rows of dense ``X`` into ``out`` (which may be ``X``),
    in parallel. Zero rows are left as zeros."""
    for i in numba.prange(X.shape[0]):
        s = 0.0
        for j in range(X.shape[1]):
            s += np.float64(X[i, j]) * np.float64(X[i, j])
        scale = 1.0 / np.sqrt(s) if s > 0.0 else 1.0
        for j in range(X.shape[1]):
            out[i, j] = X[i, j] * scale
    return out


# Corrections alone, for results that are already sorted and mapped (the
# quantized search does both in its own compiled call): each matches the
# distances (values and dtype) of the finish_query_* function of that name.


@numba.njit(cache=True)
def correct_sorted_sqrt(distances):
    out = np.empty(distances.shape, dtype=np.float32)
    for i in range(distances.shape[0]):
        for j in range(distances.shape[1]):
            out[i, j] = np.sqrt(distances[i, j])
    return out


@numba.njit(cache=True, fastmath=True)
def correct_sorted_alternative_cosine(distances):
    out = np.empty(distances.shape, dtype=np.float64)
    for i in range(distances.shape[0]):
        for j in range(distances.shape[1]):
            out[i, j] = max(0.0, 1.0 - pow(2.0, -np.float64(distances[i, j])))
    return out


@numba.njit(cache=True, fastmath=True)
def correct_sorted_alternative_hellinger(distances):
    out = np.empty(distances.shape, dtype=np.float64)
    for i in range(distances.shape[0]):
        for j in range(distances.shape[1]):
            out[i, j] = np.sqrt(max(0.0, 1.0 - pow(2.0, -np.float64(distances[i, j]))))
    return out


@numba.njit(cache=True, fastmath=True)
def finish_query_alternative_hellinger(indices, distances, vertex_order):
    """As finish_query_no_correction, with distances mapped by sqrt(1 - 2**-d),
    clamped at 0 (float64, as correct_alternative_hellinger returns)."""
    _deheap_rows_inplace(indices, distances)
    n, k = indices.shape
    out_indices = np.empty((n, k), dtype=vertex_order.dtype)
    out_distances = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        for j in range(k):
            out_indices[i, j] = vertex_order[indices[i, j]]
            out_distances[i, j] = np.sqrt(
                max(0.0, 1.0 - pow(2.0, -np.float64(distances[i, j])))
            )
    return out_indices, out_distances
