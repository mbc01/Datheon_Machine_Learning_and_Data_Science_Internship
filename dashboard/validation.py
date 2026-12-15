"""Input contracts for the portable dashboard build."""

import json
import math
import re
from hashlib import sha256
from pathlib import Path

CHECKSUMS = {
    "churn": "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91",
    "housing": "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
    "iris": "9cc1c345c71bcc9b486b74cbf6063fa66f4bb5e0f603a4b3c3471ec2e5e8e355",
}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def word(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-z]+", value))


def validate_sentiment(bundle):
    if not isinstance(bundle, dict) or not finite(bundle.get("bias")):
        raise ValueError("Invalid sentiment model intercept")
    accuracy = bundle.get("accuracy")
    if not finite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError("Expected sentiment accuracy between zero and one")
    stop = bundle.get("stop")
    lemmas = bundle.get("lemmas")
    if not isinstance(stop, list) or not stop or not all(map(word, stop)):
        raise ValueError("Invalid review stopwords")
    if (
        not isinstance(lemmas, dict)
        or not lemmas
        or not all(word(k) and word(v) for k, v in lemmas.items())
    ):
        raise ValueError("Invalid review lemma mapping")
    terms = bundle.get("terms")
    if not isinstance(terms, dict) or not terms:
        raise ValueError("Missing review vocabulary")
    for key, weights in terms.items():
        if not (
            re.fullmatch(r"(?:not_)?[a-z]+(?: (?:not_)?[a-z]+)?", key)
            and isinstance(weights, list)
            and len(weights) == 2
            and all(map(finite, weights))
            and weights[0] > 0
        ):
            raise ValueError("Invalid review term or TF-IDF weights")


def preflight(folder=Path("Datasets")):
    model = folder / "sentiment-model.json"
    files = {name: folder / f"{name}.csv" for name in CHECKSUMS}
    missing = [p.name for p in [*files.values(), model] if not p.is_file()]
    if missing:
        raise ValueError(
            f"Missing {', '.join(missing)}. Run the project notebooks first."
        )
    for name, path in files.items():
        if sha256(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
            raise ValueError(
                f"{path.name} changed. Restore the verified source before rebuilding."
            )
    bundle = json.loads(model.read_text(encoding="utf-8"))
    validate_sentiment(bundle)
    return bundle
