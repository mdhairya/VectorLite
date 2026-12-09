"""Exact local nearest-neighbor search."""
import json
from math import dist, fsum, hypot, isfinite
from pathlib import Path
from random import Random
from time import perf_counter


class Index:
    def __init__(self, dimension):
        if type(dimension) is not int or dimension < 1:
            raise ValueError("dimension must be a positive integer")
        self.dimension = dimension
        self.entries = {}

    def vector(self, values):
        vector = tuple(map(float, values))
        if len(vector) != self.dimension or any(not isfinite(x) or abs(x) > 1e100 for x in vector):
            raise ValueError("expected finite coordinates with the configured dimension")
        return vector

    def add(self, key, values, metadata=None):
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a nonempty string")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        vector = self.vector(values)
        metadata = json.loads(json.dumps(metadata or {}, allow_nan=False))
        self.entries[key] = (vector, metadata)

    def search(self, query, k=5, metric="cosine", where=None):
        query = self.vector(query)
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if metric not in ("dot", "cosine", "euclidean"):
            raise ValueError("unknown metric")
        norm = hypot(*query)
        rows = []
        for key, (vector, metadata) in self.entries.items():
            if where and any(name not in metadata or metadata[name] != value
                             for name, value in where.items()):
                continue
            if metric == "euclidean":
                score = dist(query, vector)
            else:
                score = fsum(x * y for x, y in zip(query, vector))
                if metric == "cosine":
                    other = hypot(*vector)
                    score = score / norm / other if norm and other else 0.0
                    score = max(-1.0, min(1.0, score))
            rows.append((key, score))
        return sorted(rows, key=lambda row: (row[1] if metric == "euclidean" else -row[1],
                                              row[0]))[:k]

    def batch(self, queries, **options):
        return [self.search(query, **options) for query in queries]

    def save(self, path):
        payload = {"version": 1, "dimension": self.dimension, "entries": self.entries}
        Path(path).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("unsupported index version")
        index = cls(payload["dimension"])
        for key, (vector, metadata) in payload["entries"].items():
            index.add(key, vector, metadata)
        return index


if __name__ == "__main__":
    rng = Random(17)
    index = Index(12)
    for i in range(500):
        index.add(str(i), [rng.random() for _ in range(12)])
    keys = list(index.entries)[:20]
    start = perf_counter()
    found = index.batch([index.entries[key][0] for key in keys], k=1, metric="euclidean")
    elapsed = perf_counter() - start
    hits = sum(result[0][0] == expected for result, expected in zip(found, keys))
    print(f"Self-retrieval {hits}/{len(keys)} from 500 vectors in {elapsed * 1000:.2f} ms")
