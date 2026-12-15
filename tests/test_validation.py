import tempfile
import unittest
from pathlib import Path

from dashboard.validation import preflight, validate_sentiment


class InputTests(unittest.TestCase):
    def setUp(self):
        self.valid = dict(
            bias=0,
            accuracy=0.84,
            stop=["a"],
            lemmas={"films": "film"},
            terms={"not_good film": [2.0, -0.4]},
        )

    def test_valid_terms(self):
        validate_sentiment(self.valid)

    def test_invalid_bundle(self):
        for key, value in [
            ("bias", float("inf")),
            ("accuracy", 1.1),
            ("accuracy", True),
            ("stop", "bad"),
            ("lemmas", {}),
            ("terms", {}),
            ("terms", {"ok": [0, 1]}),
            ("terms", {"ok": [1, float("nan")]}),
            ("terms", {"bad": [1]}),
            ("terms", {"<tag>": [1, 0]}),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_sentiment({**self.valid, key: value})

    def test_missing_and_changed_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Run the project notebooks"):
                preflight(root)
            for name in [
                "iris.csv",
                "churn.csv",
                "housing.csv",
                "sentiment-model.json",
            ]:
                (root / name).write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                preflight(root)
