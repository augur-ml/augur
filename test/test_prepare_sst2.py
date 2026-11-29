from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import prepare_sst2


def record(index, label):
    return {"idx": index, "sentence": f"sentence {index}", "label": label}


class PrepareSst2Test(unittest.TestCase):
    def test_balanced_subset_uses_global_hash_order(self):
        rows = [record(index, index % 2) for index in range(8)]
        wanted = [7, 5, 6, 0]
        for source in (rows, reversed(rows)):
            subset = prepare_sst2.training_subset(prepare_sst2.normalize_rows(source), per_label=2)
            self.assertEqual([entry["id"] for entry in subset], wanted)
            self.assertEqual(subset[0], {"id": 7, "sentence": "sentence 7", "label": 1})

    def test_validation_keeps_source_order(self):
        self.assertEqual(
            [entry["id"] for entry in prepare_sst2.normalize_rows([record(7, 1), record(2, 0)])],
            [7, 2],
        )

    def test_rejects_empty_splits_bad_labels_and_duplicate_ids(self):
        for rows in ([], [record(0, -1)], [record(0, 2)], [record(0, True)],
                     [record(0, 0), record(0, 1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                prepare_sst2.normalize_rows(rows)

    def test_rejects_too_few_examples_of_either_label(self):
        rows = prepare_sst2.normalize_rows([record(0, 0), record(1, 1), record(2, 1)])
        with self.assertRaises(ValueError):
            prepare_sst2.training_subset(rows, per_label=2)

    def test_cached_parquet_must_match_pin(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "cached.parquet"
            source.write_bytes(b"downloaded data")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_sst2.check_digest(source, sha256(b"different data").hexdigest())
            self.assertEqual(source.read_bytes(), b"downloaded data")


if __name__ == "__main__":
    unittest.main()
