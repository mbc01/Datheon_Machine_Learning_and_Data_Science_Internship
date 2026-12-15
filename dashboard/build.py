"""Export browser models. Run from the repository root after running the notebooks."""

import base64
import gzip
import json
from pathlib import Path
from validation import preflight

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


def split(file, target):
    data = pd.read_csv(f"Datasets/{file}.csv")
    y = data.pop(target)
    if file == "churn":
        data.pop("customerID")
        data.TotalCharges = pd.to_numeric(data.TotalCharges, errors="coerce")
        y = y.eq("Yes").astype(int)
    return train_test_split(
        data,
        y,
        random_state=42,
        test_size=0.2,
        stratify=None if file == "housing" else y,
    )


def points(x, y, columns):
    rows = x[columns].assign(label=y)
    return rows.sample(min(550, len(rows)), random_state=42).values.tolist()


def iris():
    x, test, y, _ = split("iris", "species")
    model = QuadraticDiscriminantAnalysis().fit(x, y)

    # Recover each class's quadratic log score through finite differences.
    def score(v):
        return model.decision_function(pd.DataFrame([v], columns=x.columns))[0]

    base = score(np.zeros(4))
    eye = np.eye(4)
    linear = [(score(e) - score(-e)) / 2 for e in eye]
    quad = [[(score(e + f) - score(e) - score(f) + base) / 2 for f in eye] for e in eye]
    return (
        dict(
            base=base,
            linear=linear,
            quad=quad,
            classes=model.classes_,
            dots=points(x, y, ["petal_length", "petal_width"]),
        ),
        test,
        model.predict_proba(test),
    )


def churn():
    x, test, y, _ = split("churn", "Churn")
    nums = x.select_dtypes("number").columns.tolist()
    cats = x.columns.difference(nums).tolist()
    step = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(lambda a: np.column_stack([a, np.log1p(a)])),
        StandardScaler(),
    )
    prep = ColumnTransformer(
        [("num", step, nums), ("cat", OneHotEncoder(handle_unknown="ignore"), cats)]
    )
    model = make_pipeline(
        prep, LogisticRegression(C=1, class_weight="balanced", max_iter=2000)
    ).fit(x, y)
    scaler = prep.named_transformers_["num"][-1]
    coef = model[-1].coef_[0]
    start = 2 * len(nums)
    weights = coef[:start] / scaler.scale_
    bias = model[-1].intercept_[0] - weights @ scaler.mean_
    lookups = {}
    for key, values in zip(cats, prep.named_transformers_["cat"].categories_):
        lookups[key] = dict(zip(values, coef[start : start + len(values)]))
        start += len(values)
    return (
        dict(
            impute=prep.named_transformers_["num"][0].statistics_,
            nums=nums,
            weights=weights,
            bias=bias,
            lookups=lookups,
            dots=points(x, y, ["tenure", "MonthlyCharges"]),
        ),
        test,
        model.predict_proba(test)[:, 1],
    )


def housing():
    x, test, y, _ = split("housing", "median_house_value")

    def engineer(d):
        return d.assign(
            rooms=d.total_rooms / d.households,
            occupancy=d.population / d.households,
            bedrooms=d.total_bedrooms / d.total_rooms,
            interaction=d.median_income * (d.total_rooms / d.households),
        ).drop(columns=["total_rooms", "population", "total_bedrooms"])

    nums = engineer(x).select_dtypes("number").columns.tolist()
    prep = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                nums,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                ["ocean_proximity"],
            ),
        ]
    )
    model = XGBRegressor(
        n_estimators=650,
        learning_rate=0.055,
        max_depth=7,
        min_child_weight=4,
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=1,
    ).fit(prep.fit_transform(engineer(x)), y)
    data = json.loads(model.get_booster().save_raw(raw_format="json"))["learner"]
    scaler = prep.named_transformers_["num"][-1]
    trees = [
        [
            t[k]
            for k in (
                "left_children",
                "right_children",
                "split_indices",
                "split_conditions",
            )
        ]
        for t in data["gradient_booster"]["model"]["trees"]
    ]
    return (
        dict(
            impute=prep.named_transformers_["num"][0].statistics_,
            nums=nums,
            mean=scaler.mean_,
            scale=scaler.scale_,
            categories=prep.named_transformers_["cat"].categories_[0][1:],
            base=float(data["learner_model_param"]["base_score"].strip("[]")),
            trees=trees,
            dots=points(x, y, ["median_income"]),
        ),
        test,
        model.predict(prep.transform(engineer(test))),
    )


def build():
    """Render only after input validation, fitting and serialization succeed."""
    models = {"sentiment": preflight()}
    template = Path("dashboard/template.html").read_text(encoding="utf-8")
    if template.count("MODEL_DATA") != 1:
        raise ValueError(
            "Expected one MODEL_DATA placeholder in dashboard/template.html"
        )
    for name, fn in [("iris", iris), ("housing", housing), ("churn", churn)]:
        models[name], test, expected = fn()
        # Local parity fixtures only. Never embedded in the public dashboard.
        Path(f"Datasets/{name}-check.json").write_text(
            json.dumps(
                [
                    json.loads(test.to_json(orient="records", double_precision=15)),
                    expected.tolist(),
                ]
            )
        )
    raw = json.dumps(
        models, default=lambda a: a.tolist(), separators=(",", ":"), allow_nan=False
    )
    payload = base64.b64encode(gzip.compress(raw.encode(), mtime=0)).decode()
    output = Path("index.html.tmp")
    output.write_text(template.replace("MODEL_DATA", payload), encoding="utf-8")
    output.replace("index.html")


if __name__ == "__main__":
    try:
        build()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Dashboard build failed: {exc}") from exc
