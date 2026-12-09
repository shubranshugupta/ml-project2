# Final model and test set evaluation

- Notebook: [`notebooks/18_final_test_evaluation.ipynb`](../notebooks/18_final_test_evaluation.ipynb)
- Saved model: `models/final_model.joblib`
- Model details: `models/final_model_info.json`

## What it does

This is the only notebook that uses the test set. It does four things:

1. States the final model and the reasons for it, before the test set is loaded.
2. Fits the final model on the whole training set and scores it on the test set.
3. Scores every other model on the test set too, as a report.
4. Saves the fitted final model for the Streamlit app.

## The final model

**The average of Lasso and XGBoost:** `prediction = (Lasso + XGBoost) / 2`

| Member | Features | Target | Settings |
|---|---|---|---|
| Lasso | with new features | `charges` | `alpha = 10` |
| XGBoost | with new features | `log(charges)`, turned back into dollars | 500 trees, learning rate 0.01, depth 4, `subsample = 0.8` |

The team chose it from the cross-validation results (notebook 17):

- RMSE of 4,613, tied with the best single model (Lasso, 4,598).
- MAE of 2,312, which is 245 dollars lower than Lasso's.
- 87.1% of predictions within 2,000 dollars, the highest of any model tested.
- Better than Lasso for both smokers and non-smokers.
- As good as the three-model average, with one model fewer.

## Results on the test set

All numbers are outputs of the notebook.

| Metric | Cross-validation (training set) | Test set |
|---|---|---|
| R² | 0.849 | 0.927 |
| RMSE | 4,613 | 3,252 |
| MAE | 2,312 | 1,694 |
| Predictions within 2,000 dollars | 87.1% | 91.4% |
| Mean residual | 407 too low | 242 too high |

### Why the test scores are better than cross-validation

A test score that beats cross-validation is unusual, so the notebook checks why.

- **The test set has fewer hard cases.** Only 9 of the 268 test rows (3.4%) are predicted more than 10,000 dollars too low. In cross-validation on the training set it was 77 of 1,069 (7.2%).
- **These rows drive RMSE.** They are the people whose high charges the six features cannot explain. Each one adds a very large error, and RMSE squares the errors.
- **The split could not balance them.** It was stratified on `smoker`, which balanced smokers. Nothing in the features identifies the hard cases, so they fell unevenly by chance.
- **All 13 models improved by about the same amount** (test RMSE is 1,336 dollars lower than cross-validation RMSE on average). That confirms the cause is the sample, not our model.

### How to report this

- The test scores are **honest but probably optimistic**. They are a correct measurement on these 268 people.
- For new data, expect performance **between the two estimates**: an RMSE between about 3,250 and 4,600.
- The cross-validation figure rests on four times as many rows.
- **State both numbers in the report.** Quoting only the test R² of 0.927 would overstate what to expect.

### The bias changed sign

The model was 407 dollars too low on average in cross-validation and 242 too high on the test set. With fewer under-predicted people in the test set, the average moves the other way. The bias depends on how many hard cases a sample contains, so it should not be quoted as a fixed number.

## All models on the test set

This table is a report. It was not used to choose the model. Sorted by test RMSE.

| Model | Test R² | Test RMSE | Test MAE | CV RMSE | CV MAE |
|---|---|---|---|---|---|
| Ensemble: simple averaging (3 models) | 0.928 | 3,228 | 1,632 | 4,635 | 2,267 |
| **Ensemble: average of Lasso and XGBoost (final)** | **0.927** | **3,252** | **1,694** | **4,613** | **2,312** |
| Random Forest | 0.926 | 3,266 | 1,600 | 4,744 | 2,264 |
| Bagging | 0.925 | 3,277 | 1,607 | 4,736 | 2,268 |
| XGBoost | 0.925 | 3,293 | 1,565 | 4,725 | 2,209 |
| Decision Tree | 0.924 | 3,315 | 1,753 | 4,852 | 2,465 |
| Ensemble: stacking | 0.924 | 3,315 | 2,000 | 4,613 | 2,595 |
| Lasso Regression | 0.922 | 3,348 | 1,996 | 4,598 | 2,557 |
| Ridge Regression | 0.922 | 3,362 | 1,997 | 4,602 | 2,558 |
| Bayesian Ridge Regression | 0.922 | 3,363 | 1,998 | 4,602 | 2,558 |
| Linear Regression | 0.921 | 3,372 | 2,006 | 4,602 | 2,556 |
| Gradient Boosting | 0.920 | 3,393 | 2,062 | 4,752 | 2,750 |
| Polynomial Regression | 0.906 | 3,683 | 2,254 | 4,757 | 2,748 |

- **The final model is second of 13 on RMSE and fifth on MAE.**
- **The three-model average is 24 dollars ahead on RMSE.** On 268 rows that means nothing.
- **We did not switch to it.** The choice was fixed on cross-validation, where the two averages were tied and the two-model one was simpler. Changing after seeing test scores would be choosing by test score.
- **The models are still close.** Leaving out Polynomial Regression, test RMSE runs from 3,228 to 3,393.
- **The linear models are about 640 dollars too high on average on the test set.** A linear model fitted with squared error raises everyone's prediction slightly to make up for the few people it badly under-predicts. With fewer such people in the test set, that shows as predictions that are too high.
- **Polynomial Regression is last,** which matches the overfitting found in notebook 05.

## Why it is done this way

### The choice is written down before the test set is loaded

- **Why:** the project statement says the test set must not be used for model selection or tuning. Section 1 of the notebook records the choice and its reasons first, so the order is clear to anyone reading it.

### The test set is used once

- **Why:** each time a decision is made after looking at test scores, the test set becomes a little less of an honest check. It was opened once, after every decision was made.
- **What this means now:** the model, its settings and the features must not be changed because of anything in this notebook. Doing so would be tuning on the test set.

### All models are scored, not only the final one

- **Why:** the report needs a full table, and seeing all 13 models move together is what proves the better test scores come from the sample.
- **Why this is allowed:** the choice was already fixed, so the table reports results and does not select anything.

### The final model is fitted on all the training rows

- **Why:** in cross-validation, each model saw only four fifths of the training rows at a time. Once the choice is made, there is no reason to hold any training rows back.
- **Not fitted on train plus test.** The test rows stay unseen by the saved model, so the test scores describe the exact model the app uses.

### One file holds everything

- **Why:** the statement requires the app to load the trained model and its preprocessing pipeline. The saved object is the whole ensemble: both members, each with its own fitted preprocessing. The app passes in six raw values and gets back dollars. There is no separate scaler or encoder file that could get out of step with the model.

### `joblib` and a separate JSON file

- **Why `joblib`:** it is the standard way to save scikit-learn models.
- **Why the JSON file:** the app can show the model's name, settings and scores without anyone typing them in by hand. It also records the library versions.

### The `.gitignore` exception

- **Why:** `models/` was git-ignored, so the saved model would never have been committed or submitted. Only `final_model.joblib` and `final_model_info.json` are allowed through. The file is about 800 KB.

## How to use the saved model

```python
import joblib
import pandas as pd

model = joblib.load("models/final_model.joblib")

person = pd.DataFrame([{
    "age": 40,
    "sex": "female",
    "bmi": 28.0,
    "children": 2,
    "smoker": "no",
    "region": "northwest",
}])

prediction = model.predict(person)[0]
```

For this example the notebook gives 8,535.25: the average of Lasso's 9,372.75 and XGBoost's 7,697.76.

To show the two parts in the app:

```python
lasso_part = model.named_estimators_["lasso"].predict(person)[0]
xgboost_part = model.named_estimators_["xgboost"].predict(person)[0]
```

Allowed values:

| Column | Values |
|---|---|
| `age` | a number (the training data covers 18 to 64) |
| `sex` | `female`, `male` |
| `bmi` | a number (the training data covers about 16 to 53) |
| `children` | a whole number (the training data covers 0 to 5) |
| `smoker` | `no`, `yes` |
| `region` | `northeast`, `northwest`, `southeast`, `southwest` |

Any other text value for `sex`, `smoker` or `region` raises an error, so the app should use drop-down lists.

## Things to know

- **The saved model depends on `src/preprocessing.py`.** Python must be able to import it when the model is loaded. Start the app from the project root (`streamlit run app.py`).
- **Re-save the model if `src/preprocessing.py` changes.** The file stores a reference to `add_features`, not a copy of it.
- **Library versions matter.** The model was saved with scikit-learn 1.9.1 and xgboost 3.2.0. Loading it with very different versions may fail or give a warning.
- **Outside the training range the model is guessing.** It has never seen anyone under 18 or over 64.

## How it works

| Section | Steps |
|---|---|
| 1 | States the final model and the cross-validation evidence for it. |
| 2 | Loads `train.csv` and `test.csv`. |
| 3 | Builds the final model, fits it on the training set, predicts the test set, computes R², RMSE and MAE. |
| 4 | Puts the cross-validation scores (read from `results/`) next to the test scores. |
| 5 | Test residuals: two scatter plots, a summary by smoker group, a histogram. |
| 6 | Rebuilds all 13 models with their tuned settings, fits each on the training set, scores each on the test set. |
| 7 | Saves the model and its details, loads it back, and checks the predictions match. |
| 8 | What we learned. |

## How to run it

1. Run `02_eda.ipynb` so the data files exist, and notebooks 04 to 17 so the `results` folder is complete.
2. Open `notebooks/18_final_test_evaluation.ipynb` in VS Code, select the `idk_ml` kernel and choose **Run All**. It takes a minute or two.

Running it again gives the same numbers and overwrites the two files in `models/`.
