"""Check the corrected cohort, checkpoint provenance and tied votes on CPU."""
import csv
import json
import unittest
from unittest.mock import patch

from dataset import CLASSES, ROOT, split_rows
from ensemble import predict, vote
from model import torch
from retrain import FINAL, training_rows
from train import STAGES


class ReviewTests(unittest.TestCase):
    def test_training_set_and_heads(self):
        keep, y, record = training_rows()
        actual = {p: CLASSES[c] for (p, _), c in zip(
            (row for i, row in enumerate(split_rows("train")) if keep[i]), y, strict=True)}
        self.assertEqual(len(actual), 20895)
        with (ROOT / "corrections.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p, new = row["relative_path"], row["corrected"]
                if new == "exclude":
                    self.assertNotIn(p, actual)
                else:
                    self.assertEqual(actual[p], new)
                    self.assertNotEqual(actual[p], row["original"])
        for name in STAGES:
            state = torch.load(FINAL / f"{name}.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state["training_rows_sha256"], record["training_rows_sha256"])

    def test_reject_unreviewed(self):
        with patch("ensemble.torch.load", return_value={"stage": "cls"}):
            with self.assertRaises(ValueError):
                predict("cls", "val", "reviewed-only")

    def test_tie(self):
        # Four heads vote 2:2:0. A non-winner can have the highest mean probability.
        p = torch.tensor([[[.41,.19,.40]], [[.41,.19,.40]],
                          [[.15,.45,.40]], [[.15,.45,.40]]])
        soft, hard, ties = vote(p)
        self.assertEqual((soft.item(), hard.item(), ties), (2, 1, 1))

    def test_predictions(self):
        for name in ("", "vote_"):
            data = json.loads((FINAL / f"{name}test.json").read_text())
            results = data["metrics" if name else "test"]
            with (FINAL / f"{name}predictions.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            expected = [(p, CLASSES[i]) for p, i in split_rows("test")]
            self.assertEqual([(r["relative_path"], r["original"]) for r in rows], expected)
            for key, metrics in results.items():
                self.assertEqual(sum(r[key] == r["original"] for r in rows), metrics["correct"])


if __name__ == "__main__":
    unittest.main()
