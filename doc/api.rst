PyNNDescent API Guide
=====================

PyNNDescent has only two classes :class:`NNDescent` and :class:`PyNNDescentTransformer`.

PyNNDescent
-----------

.. autoclass:: pynndescent.pynndescent_.NNDescent
   :members:

.. autoclass:: pynndescent.pynndescent_.PyNNDescentTransformer
   :members:

Out-of-core graph construction
------------------------------

For data too large to hold in memory, :func:`build_knn_graph` builds the k-NN graph
by splitting the data into overlapping clusters, building each with
:class:`NNDescent`, and merging the results.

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