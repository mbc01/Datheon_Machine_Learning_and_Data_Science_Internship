# Datheon · Machine Learning & Data Science Internship

**[Open Model Lab](https://mbc01.github.io/Datheon_Machine_Learning_and_Data_Science_Internship/)** · [Watch the 51-second demo](https://mbc01.github.io/Datheon_Machine_Learning_and_Data_Science_Internship/media/model-lab.mp4) · [Download the offline HTML](https://github.com/mbc01/Datheon_Machine_Learning_and_Data_Science_Internship/raw/refs/heads/main/index.html) · [Rebuild and verify](dashboard/README.md) · [Audit and test results](AUDIT.md)

Try four trained models directly in your browser. Start with a new telecom subscriber and switch the contract from monthly to two years. Does the score cross the alert threshold? Change tenure next and compare.

[![Model Lab showing predicted Iris species and the training distribution](media/dashboard.png)](https://mbc01.github.io/Datheon_Machine_Learning_and_Data_Science_Internship/)

## Results across matched validation folds

Each notebook compares the required models with additional candidates. The table reports **mean validation scores** on the training portion only. Each comparison uses the same rows for every candidate within that task.

| Task | Metric | Original model | Highest validation mean | Folds |
|---|---|---|---|---|
| Iris | Accuracy | Logistic regression 96.08% | QDA **96.75%** | 5 × 10 rounds |
| Housing | R² | OLS 0.6332 | Boosted trees **0.8505** | 5 |
| Churn | ROC-AUC | XGBoost 0.8465 | Logistic regression with log features **0.8509** | 5 × 3 rounds |
| Reviews | Accuracy | Multinomial NB 84.07% | Linear SVM **84.65%** | 5 |

**The strongest gain was in housing.** When entire geographic grid squares were withheld, boosted trees still led OLS by 0.1349 R². The smaller Iris and churn gains are within observed fold variation.

### Original 20% test split

The original test results were known before the additional experiments. These comparisons describe the same test rows and need independent replication. The task sections below retain the original benchmark results.

| Task | Original | Additional model | Practical effect |
|---|---:|---:|---|
| Iris accuracy | 93.33% | 100% | QDA classified two more flowers correctly out of 30 |
| Housing RMSE | $71,190 | $43,448 | Boosted trees cut RMSE by 39% and achieved R² of 0.8559 |
| Churn ROC-AUC | 0.8448 | 0.8487 | At 281 contacts, logistic regression found one fewer departure than XGBoost |

## Task 1 · [Iris species classification](Projects/Iris-Classification/iris.ipynb)

Can four measurements identify a flower? Both original classifiers got **28 of 30** test flowers right. Each correctly identified every setosa and swapped one versicolor and one virginica. The decision plots show how different boundaries can produce identical scores.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 93.33% | 93.33% | 93.33% | 93.33% |
| Decision tree | 93.33% | 93.33% | 93.33% | 93.33% |

## Task 2 · [California housing regression](Projects/Housing-Price-Prediction/housing.ipynb)

How well can district characteristics predict median house value? Ordinary least squares had the lowest linear-model test RMSE on 4,128 districts. The gap between the three fitted models was under $17, too small to support a strong preference from this split.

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

## Task 4 · [Review sentiment classification](Projects/Review-Sentiment/sentiment.ipynb)

Type a short English review into **Review sentiment** in Model Lab. The words stay in the browser. Each bar shows how a term shifts the score toward one of the two labels. The demo uses Multinomial Naive Bayes. Its confidence is uncalibrated, and mixed opinions or sarcasm can be misleading.

We cleaned 2,000 Amazon and IMDb sentences with tokenization, stopword filtering, dictionary-based lemmatization and a simple negation rule. After filtering duplicates, conflicts and empty inputs, 1,557 sentences went to training and 390 to testing. The pipeline learns TF-IDF weights for words and word pairs inside each training fold.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 83.08% | 0.8307 |
| Logistic regression | 80.26% | 0.8023 |
| Linear SVM | 81.54% | 0.8151 |

Naive Bayes identified 324 of 390 labels correctly. It performed better on Amazon (87.6%) than IMDb (78.7%). Source data adapted from D. Kotzias, [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI, 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

![Sentiment demo showing negative and positive contributions](media/reviews.png)

## Reproduce the results

Tested with Python 3.14.6 on Linux. From the repository root run

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open any notebook in its own folder and choose **Run All**. The first run downloads the dataset into the local Datasets folder and verifies its SHA-256 checksum. Subsequent runs reuse that copy. The original splits use seed 42. Additional randomized validation for the first three tasks uses seed 2026. Review validation uses seed 42.

Sources for the first two tasks are [Iris from Seaborn](https://github.com/mwaskom/seaborn-data/blob/master/iris.csv) and [California housing from Hands-On Machine Learning](https://github.com/ageron/handson-ml2/blob/master/datasets/housing/housing.csv).
