"""Fast unit tests, independent of model downloads."""
import unittest
from clean import reviewed_labels


class LabelsTest(unittest.TestCase):
    def setUp(self):
        self.entries = [("dog/a", 4), ("cat/b", 1)]
        self.edit = dict(relative_path="dog/a", original="dog", corrected="cat", evidence="test")

    def test_correct_and_preserve(self):
        self.assertEqual(reviewed_labels(self.entries, [self.edit]).tolist(), [1, 1])
        self.assertEqual(self.entries[0][1], 4)

    def test_invalid_corrections_rejected(self):
        for update in [dict(relative_path="test/c"), dict(original="cow"),
                       dict(evidence=""), dict(corrected="dog"), dict(corrected="unknown")]:
            with self.assertRaises(ValueError):
                reviewed_labels(self.entries, [{**self.edit, **update}])
        with self.assertRaises(ValueError):
            reviewed_labels(self.entries, [self.edit, self.edit])


if __name__ == "__main__":
    unittest.main()
