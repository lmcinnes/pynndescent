Semantic Search with Sample Identifiers
=======================================

``NNDescent`` identifies indexed points by zero-based row position
(``0`` to ``n_samples - 1``). ``query()`` and ``query_indices()`` return
those original row positions even after internal graph reordering during
``prepare()``. To map nearest neighbors back to images, documents, or
database records, store sample identifiers in a sequence aligned with the
rows of your embedding matrix.

Indexing embeddings and mapping query results
---------------------------------------------

The example below indexes synthetic image embeddings with cosine distance
and keeps a matching ``image_ids`` list. Passing a 2-D query array
returns neighbor row positions and distances that map directly back to
``image_ids``.

.. code:: python

    import numpy as np
    from pynndescent import NNDescent

    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(500, 64)).astype(np.float32)
    image_ids = [f"img_{i:04d}.jpg" for i in range(len(embeddings))]

    index = NNDescent(embeddings, metric="cosine", random_state=42)
    index.prepare()

    # query() expects a 2-D array of shape (n_queries, n_features).
    # For a single query vector q, pass q[None, :].
    queries = np.vstack([embeddings[12], embeddings[250]])
    indices, distances = index.query(queries, k=3)

    for query_idx, (row_ids, row_dists) in enumerate(zip(indices, distances)):
        matches = [
            (image_ids[int(idx)], float(dist))
            for idx, dist in zip(row_ids, row_dists)
            if idx >= 0
        ]
        print(f"Query {query_idx}: {matches}")

When distances are unneeded, call ``query_indices()`` (or pass
``return_distances=False`` to ``query()``) to return only the neighbor
index array.

.. code:: python

    neighbor_rows = index.query_indices(queries, k=3)
    matched_ids = [
        [image_ids[int(idx)] for idx in row if idx >= 0]
        for row in neighbor_rows
    ]
    print(matched_ids)

When your metadata lives in a database or dictionary, use each returned
integer position as the lookup key (or map row positions to primary keys
stored in a list or NumPy array). If you serialize the index with
``pickle``, persist the identifier sequence alongside it and preserve its
row order because ``NNDescent`` stores only the numeric vectors and graph
structure.

Handling missing neighbors
--------------------------

``query()`` uses ``-1`` as a sentinel for unfilled neighbor slots. This
happens, for example, when ``k`` exceeds the number of indexed items or
when a query row is all zeros under an angular metric such as
``"cosine"``. Always check ``idx >= 0`` before indexing ``image_ids``. Negative
indexing in Python sequences and NumPy arrays silently returns the last
identifier.

.. code:: python

    zero_query = np.zeros((1, embeddings.shape[1]), dtype=np.float32)
    zero_indices, zero_distances = index.query(zero_query, k=3)

    valid_matches = [
        (image_ids[int(idx)], float(dist))
        for idx, dist in zip(zero_indices[0], zero_distances[0])
        if idx >= 0
    ]
    print(f"Raw indices: {zero_indices[0]}, valid matches: {valid_matches}")

Keeping identifiers aligned after updates
-----------------------------------------

When updating a dense index with ``update()``, existing row positions
remain stable. Rows passed via ``xs_updated`` replace the embeddings at
``updated_indices`` in place, while rows passed via ``xs_fresh`` are
appended starting at the previous row count. Apply the same in-place
replacements and appends to ``image_ids`` so row positions stay aligned.

.. code:: python

    replaced_embedding = rng.normal(size=(1, 64)).astype(np.float32)
    fresh_embeddings = rng.normal(size=(2, 64)).astype(np.float32)

    index.update(
        xs_fresh=fresh_embeddings,
        xs_updated=replaced_embedding,
        updated_indices=[12],
    )
    image_ids[12] = "img_0012_v2.jpg"
    image_ids.extend(["img_0500.jpg", "img_0501.jpg"])

    check_queries = np.vstack([replaced_embedding, fresh_embeddings])
    updated_rows = index.query_indices(check_queries, k=1)
    print([image_ids[int(row[0])] for row in updated_rows if row[0] >= 0])

For sparse indexes, ``update()`` is not yet supported, so rebuild the
index with the updated embedding matrix and identifier sequence.

Related guides
--------------

For quantized search (``"sq8"``, ``"sq4"``), maximum inner product search
(``metric="mips"``), and adapting an index to cross-modal query workloads
(such as text queries searching image embeddings) with
``prepare(query_sample=...)``, see
:doc:`quantization_and_query_adaptation`. For full parameter details on
``NNDescent``, ``query``, ``query_indices``, and ``update``, see
:doc:`api`.
