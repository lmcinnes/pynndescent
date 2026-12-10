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

A number of internal functions can also be accessed separately for more fine tuned work.

Distance Functions
------------------

.. automodule:: pynndescent.distances
   :members: