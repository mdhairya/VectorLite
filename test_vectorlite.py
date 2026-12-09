from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vectorlite import Index


class IndexTests(unittest.TestCase):
    def test_metrics_and_filters(self):
        index = Index(2)
        index.add("close", [1, 0], {"set": "a"})
        index.add("large", [5, 1], {"set": "b"})
        index.add("zero", [0, 0])
        self.assertEqual(index.search([1, 0], 1), [("close", 1)])
        self.assertEqual(index.search([1, 0], 1, "dot"), [("large", 5)])
        self.assertEqual(index.search([1, 0], 1, "euclidean"), [("close", 0)])
        self.assertEqual(index.search([1, 0], where={"set": "a"}), [("close", 1)])
        self.assertEqual(index.search([0, 0])[0], ("close", 0))

    def test_persistence_batch_and_validation(self):
        index = Index(2)
        index.add("x", [0, 1])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            index.save(path)
            loaded = Index.load(path)
        self.assertEqual(loaded.batch([[0, 1], [1, 0]]), [[("x", 1)], [("x", 0)]])
        for invalid in ([1], [float("nan"), 0]):
            with self.assertRaises(ValueError):
                loaded.search(invalid)
