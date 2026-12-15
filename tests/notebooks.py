"""Re-run the notebooks without overwriting the published outputs."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
CHECKS = {
    "iris": """
assert scores["Logistic regression"]["accuracy"] >= .90
assert scores["Decision tree"]["accuracy"] >= .90
predictions = clone(candidates["QDA"]).fit(train,labels).predict_proba(test)
""",
    "housing": """
assert {"OLS","Ridge","Lasso"} <= set(fits)
assert reference["Boosted trees"]["RMSE"] < reference["OLS"]["RMSE"]
predictions = clone(candidates["Boosted trees"]).fit(train,labels).predict(test)
""",
    "churn": """
assert all(row[0] > .80 for row in rows.values())
predictions = clone(candidates["Logistic + logs"]).fit(train,labels).predict_proba(test)[:,1]
""",
    "sentiment": """
assert set(train.clean).isdisjoint(test.clean)
assert len(fitted) == 3 and accuracy_score(test.label,pred) >= .80
predictions = nb_model.predict_proba(test.clean)[:,1]
""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="python3")
    args = parser.parse_args()
    for task, check in CHECKS.items():
        (path,) = (ROOT / "Projects").glob(f"*/{task}.ipynb")
        print("Executing", path.name, flush=True)
        book = nbformat.read(path, 4)
        nbformat.validate(book)
        # Fail on missing cells, stale outputs, or drift between the notebook
        # estimator and the independent browser build.
        for cell in book.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        test_code = (
            check
            + f"""
import json
import numpy as np
from pathlib import Path
_, expected = json.loads(Path("../../Datasets/{task}-check.json").read_text())
assert len(predictions) == len(test) == len(expected)
np.testing.assert_allclose(predictions, expected, rtol=0, atol={0.01 if task == "housing" else 1e-8})
"""
        )
        book.cells.append(nbformat.v4.new_code_cell(test_code))
        NotebookClient(
            book,
            kernel_name=args.kernel,
            timeout=300,
            resources={"metadata": {"path": str(path.parent)}},
        ).execute()
        charts = sum(
            "image/png" in out.get("data", {})
            for c in book.cells
            for out in c.get("outputs", [])
        )
        if not charts or any(
            c.execution_count is None for c in book.cells if c.cell_type == "code"
        ):
            raise RuntimeError(f"Incomplete execution of {task}")
        print(f"PASS {task} · {charts} figures", flush=True)


if __name__ == "__main__":
    main()
