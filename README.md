# VectorLite

Exact vector retrieval with cosine similarity, dot product, and Euclidean distance. Index records support JSON metadata equality filters, batch queries, and versioned persistence.

Run with Python 3.11+ and no additional dependencies.

```sh
python vectorlite.py
python -m unittest discover -v
```

`vectorlite.py` contains the index and seeded self-retrieval benchmark. `test_vectorlite.py` verifies metric ordering, filtering, persistence, and validation. Queries scan all eligible entries and sort by score with ties broken by key. Zero vectors receive cosine score zero. This is an in-memory exact index, with no ANN index or concurrency guarantees.
