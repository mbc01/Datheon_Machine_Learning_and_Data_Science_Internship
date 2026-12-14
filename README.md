# Datheon · Machine Learning & Data Science Internship

Three supervised learning studies use the same evaluation principle. Reserve 20% of the data, fit preprocessing on training rows only, then report performance on the untouched test set. All three notebooks include saved results and figures.

## Task 1 · [Iris species classification](Projects/Iris-Classification/iris.ipynb)

Can four measurements identify a flower? Both classifiers got **28 of 30** test flowers right. Each correctly identified every setosa and swapped one versicolor and one virginica. The decision plots show how different boundaries can produce identical scores.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 93.33% | 93.33% | 93.33% | 93.33% |
| Decision tree | 93.33% | 93.33% | 93.33% | 93.33% |

## Task 2 · [California housing regression](Projects/Housing-Price-Prediction/housing.ipynb)

How well can district characteristics predict median house value? Ordinary least squares had the lowest test RMSE on 4,128 districts. The gap between the three fitted models was under $17, too small to support a strong preference from this split.

| Model | RMSE (USD) | MAE (USD) | R² |
|---|---:|---:|---:|
| Training mean | 114,486 | 90,607 | ≈ 0 |
| Ordinary least squares | 71,190 | 51,429 | 0.613 |
| Ridge (α = 1) | 71,199 | 51,437 | 0.613 |
| Lasso (α = 10) | 71,207 | 51,438 | 0.613 |

The notebook compares the models using five-fold tuning for Ridge and Lasso, then examines residuals. The recorded price ceiling and geographic overlap limit what we can infer about expensive or unfamiliar districts.

## Task 3 · [Customer churn prediction](Projects/Customer-Churn-Prediction/churn.ipynb)

We trained two class-weighted models on [IBM telecom records](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). Five-fold validation on 5,634 accounts preceded testing on 1,409 held-out accounts.

| Model | Test ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.8419 | 0.5253 | 0.7781 | 0.6272 |
| XGBoost | 0.8448 | 0.5092 | 0.8182 | 0.6277 |

XGBoost caught 306 of 374 departures at a threshold of 0.50. Compared with Random Forest, it caught 15 more departures and raised 32 more false alarms. Both exceeded the 0.80 ROC-AUC target. The small ranking difference on one split does not establish a clear winner. Contract type, tenure and internet service were the three strongest signals for both models.

## Reproduce the results

Tested with Python 3.14.6 on Linux. From the repository root run

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open any notebook in its own folder and choose **Run All**. The first run downloads the dataset into the local Datasets folder and verifies its SHA-256 checksum. Subsequent runs reuse that copy. All splits use seed 42.

Sources for the first two tasks are [Iris from Seaborn](https://github.com/mwaskom/seaborn-data/blob/master/iris.csv) and [California housing from Hands-On Machine Learning](https://github.com/ageron/handson-ml2/blob/master/datasets/housing/housing.csv).
