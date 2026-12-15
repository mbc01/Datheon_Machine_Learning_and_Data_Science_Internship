# Model Lab · build and verification

Open the repository's **index.html** in a modern browser. The dashboard works offline because it embeds a compressed copy of the fitted model parameters and a small sample of plotting coordinates. It makes no requests for predictions and stores no user inputs.

## Rebuild

Use the Python environment described in the main README. Run all four notebooks once. The first three cache the CSV files. The fourth exports sentiment-model.json and sentiment-check.json under Datasets. From the repository root run

```bash
python dashboard/build.py
```

The builder embeds the review parameters and fits the three tabular estimators on the same training rows as the notebooks. It creates index.html from template.html and writes local test fixtures to the ignored Datasets folder. Edit the template and regenerate the page to change the interface. If you change the models or data, rerun validation before updating the displayed benchmark numbers.

| Model | Browser calculation | Interpretation |
|---|---|---|
| Iris QDA | Evaluate the quadratic class scores and normalize with softmax | The plot omits both sepal dimensions. Two points can overlap and still have different predictions. |
| Housing XGBoost | Transform district totals, apply training statistics and follow each tree using single-precision comparisons | Median income uses units of $10,000. The price label represents historical district medians. The comparison varies income by $10,000, including its interaction with rooms. |
| Churn logistic regression | Add standardized numeric, log and category terms, then apply the logistic function | The score reflects class weighting. The demo uses tenure × monthly bill as an estimate of total charges. The notebook uses actual recorded charges. |
| Review sentiment | Match the notebook tokenizer, lemmas, negations and TF-IDF normalization, then sum term contributions and log prior odds | Unrecognized input prompts for more detail. Test parity includes the mathematical fallback to the class prior. |

## Recheck browser parity

With Node.js and Chrome installed, run the following from the root after rebuilding.

```bash
npm install --prefix .verify --no-save playwright-core
NODE_PATH="$PWD/.verify/node_modules" node dashboard/verify.cjs
```

Chrome runs offline for this check. The script compares 30 Iris, 4,128 housing, 1,409 churn and 390 sentiment predictions with Python, including records with missing values. It requires absolute error below one cent for housing and below 1e-8 for classification scores. It also tests presets, sliders, reset and horizontal overflow at 375 pixels.
