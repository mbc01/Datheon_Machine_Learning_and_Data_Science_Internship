# Submission audit · 15 December 2026

The four projects meet the modeling requirements in the [public task pack](https://www.datheon.in/training/catalog/machine-learning-and-data-science-internship#tasks-syllabus). This is a project self-assessment against [Datheon’s published rubric](https://www.datheon.in/training/policy), not an official grade or proof of submission.

## Evidence by rubric

| Area | Evidence | Limitation |
|---|---|---|
| Architecture · 25% | Standalone experiments, a Python model exporter, an input validation module, browser inference and separate test suites. [Build guide](dashboard/README.md) | The dashboard runs locally as a static application. There are no backend microservices. Three estimators are refitted by the builder and checked against the notebooks. |
| Correctness · 35% | Fresh execution of all four notebooks generated 11 figures. Browser parity passed for all 5,957 test inputs. | Matching predictions establishes implementation consistency. Generalization needs independent data. |
| Code quality · 20% | Ruff lint and formatting checks passed on all four notebooks and the Python build and test files. The README explains the evaluation splits and links to source data. | Formatting and lint checks do not replace manual review. |
| Validation and error handling · 20% | Source checksums, model schema checks, missing-value handling, impossible housing totals, blank and unknown review text, negation, input length, reset and mobile-width checks. | Scores are uncalibrated. A plausible-looking combination of slider values can still be outside the training distribution. |

## Task checks

| Task | Required work verified | Test set | Figures |
|---|---|---:|---:|
| Iris | Stratified 80/20 split, standardized logistic regression, decision tree, classification report and confusion matrices | 30 | 4 |
| Housing | Interaction terms, imputation, categorical encoding, correlated feature handling, OLS, Ridge and Lasso, RMSE, MAE, R² and residuals | 4,128 | 3 |
| Churn | One-hot encoding, class weighting, cross-validation, ROC curves, confusion matrices and feature rankings. Random Forest scored 0.8419 ROC-AUC and XGBoost scored 0.8448, both above 0.80. | 1,409 | 3 |
| Reviews | English text normalization, limited dictionary lemmatization, stopwords, tokenization, TF-IDF and Multinomial Naive Bayes. Correct on 324 of 390 examples. | 390 | 1 |

The housing geographic test includes a fold with no island examples in training. The encoder treats unseen regions as the reference category and warns during that fold. The sentiment experiment uses the public brief's product and movie review option. Three unrecognized test inputs count toward its score, while the interactive demo asks for more text.

## Reproduce

Use the repository root and the Python environment in the [README](README.md). Run each notebook once to populate the local data cache and review parameters. Select the same environment's kernel when running the suite. The commands below assume its name is python3.

```bash
python -m unittest discover -s tests -v
python dashboard/build.py
python tests/notebooks.py --kernel python3
```

The notebook runner executes cells sequentially in fresh kernels, checks rendered figures and compares predictions with local reference files. It leaves tracked notebook outputs alone. Review execution refreshes its own local parameters and reference file. Rebuild after changes, then run the [Chrome tests](dashboard/README.md#recheck-browser-parity) to check the exported models, including review preprocessing.

Optional developer checks use Ruff 0.15.1.

```bash
ruff check --no-cache Projects dashboard tests
ruff format --no-cache --check Projects dashboard tests
```

Browser agreement tolerances are one cent for housing and 1e-8 for classification. Tests ran in offline Chrome at 1280 and 375 pixels. The mobile test checks horizontal overflow, not every device or assistive technology.
