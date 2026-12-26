PyNNDescent API Guide
=====================

Use :class:`~pynndescent.NNDescent` for an in-memory index or
:class:`~pynndescent.PyNNDescentTransformer` for a scikit-learn pipeline.
For larger datasets, see the out-of-core functions below.

PyNNDescent
-----------

.. autoclass:: pynndescent.pynndescent_.NNDescent
   :members:

.. autoclass:: pynndescent.pynndescent_.PyNNDescentTransformer
   :members:
   :exclude-members: set_fit_request

Tuning dense graph construction
-------------------------------

The default ``tree_init="auto"`` chooses :doc:`overlapping_leaders` for
dense cosine and dot-product data with at least one million rows. Setting
``n_trees``, ``leaf_size``, a nondefault ``max_rptree_depth``, or an explicit
``tree_codes`` boolean keeps the RP forest. An initial graph or
``n_trees=0`` bypasses both initializers. The search tree is built separately.

To compare the initializers on a dense embedding matrix ``X``, use

.. code-block:: python

   from pynndescent import NNDescent

   leaders = NNDescent(X, metric="cosine", tree_init="leaders", random_state=42)
   forest = NNDescent(X, metric="cosine", tree_init=True, random_state=42)

Leaders can reduce time and memory spent scoring initial neighbours.
Approximate assignments and filtering of previously compared pairs can
change recall. Check recall on a sample when choosing between the two.

For dense cosine or Euclidean vectors with fewer than 512 features, use
``progressive_build="sq8"`` (equivalently, ``True``) to try the 8-bit
build explicitly. It scores the initial leaves and early rounds on codes,
then recomputes distances in float32. It works with RP trees and with
cosine leader builds. Compare time, recall and peak memory on your data,
especially around 200–384 features. The default ``"auto"`` still selects
progressive construction from 512 features up. Search quantization is
configured independently.

Three parameters control how much work each NN-descent round does.
``n_neighbors`` sets the output width. ``propagation_width`` determines which
outgoing neighbours can contribute to the forward and reverse candidate
lists. ``max_candidates`` caps each of the new and old lists after sampling.
By default the propagation width follows ``n_neighbors``, and the candidate
cap is the smaller of 60 and the propagation width. Leader builds use
32 candidate slots for propagation widths 30 and 31, retaining the
occurrence limit associated with the requested width.

For a leader build with ``n_neighbors=30``, try ``propagation_width=34``
and ``max_candidates=32`` if you need higher recall. The wider heap keeps
four extra neighbours available during construction. Capping each candidate
list at 32 lets the new and old lists fit in a single 64-bit mask, so early
rounds can still skip pairs likely to have been compared during initialization.
Larger candidate lists disable this filter. Compare recall and build time
on your data before increasing the candidate limit.

For a small output, a wider queue gives the algorithm more ways to reach
nearby points. The extra entries are discarded before the index is stored.
For a large output, a narrower queue lets the algorithm keep every improving
result in the full heap while only the closest entries propagate. This can
save work at some cost in recall. For example, with a dense matrix ``X``,

.. code-block:: python

   from pynndescent import NNDescent

   small = NNDescent(
       X, n_neighbors=15, propagation_width=22, max_candidates=22, random_state=42
   )
   large = NNDescent(
       X, n_neighbors=100, propagation_width=50, max_candidates=30, random_state=42
   )

To measure the effect on your data, compare each build to one that omits
``propagation_width`` while keeping ``max_candidates`` and ``random_state``
fixed. The public ``neighbor_graph`` includes self in its first column.

Out-of-core graph construction
------------------------------

For data too large to hold in memory, :func:`build_knn_graph` builds the k-NN graph
by splitting the data into overlapping clusters, building each with
:class:`NNDescent`, and merging the results.

.. warning::

   Use a dedicated work directory that only trusted users can modify. Saved
   global and partition indexes contain Python pickles. Loading a modified
   index can execute arbitrary code, including through ``query_partitions``.

Use finite rows for both construction and queries. Out-of-core cosine
search requires nonzero vectors. The cluster budget is a target estimated
from a sample. A large cluster can exceed it, in which case the local build
warns and proceeds.

To resume a local build, supply the same rows in the same order and the
same build settings. Each call with a work directory makes a streaming
pass over the rows to check their contents. With ``random_state=None``, a
resumed run reuses the saved seed. Close any mapped results and indexes
before using ``overwrite=True``, which starts a new build and invalidates
saved indexes. Use a fresh directory for builds made with development
versions that predate the input check.

For cosine, the choice of initializer is made separately inside each
shard. With a build width of at most 32, the automatic threshold is
100,000 rows per shard. Larger build widths use the million-row threshold.
Use ``nndescent_kwds={"tree_init": "leaders"}`` to request leaders for
smaller cosine shards. Small clusters that use exact search are unaffected.
The outer clustering, memory budget and merge are unchanged.

.. autofunction:: pynndescent.out_of_core.build_knn_graph

.. autoclass:: pynndescent.out_of_core.BlockStore
   :members:

.. automodule:: pynndescent.coarse
   :members: emeans, balance_offsets, assign_top_s, certify

Passing a dask array, a Ray Dataset or a list of Ray object refs runs the build
as dask or Ray tasks, with intermediate data held (and spilled) by the framework:

.. automodule:: pynndescent.out_of_core_backends
   :members: build

The partition of a build (``work_dir``) also answers batches of queries:

.. automodule:: pynndescent.out_of_core_query
   :members: prepare_global, GlobalIndex, query_partitions, prepare_partitions, PartitionIndex, merge_probes

A number of internal functions can also be accessed separately for more fine tuned work.

Distance Functions
------------------

.. automodule:: pynndescent.distances
   :members:
