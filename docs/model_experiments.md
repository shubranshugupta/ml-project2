# Model experiments

Notebooks:

| Notebook | Model |
|---|---|
| [`04_linear_regression.ipynb`](../notebooks/04_linear_regression.ipynb) | Linear Regression (OLS) |
| [`05_polynomial_regression.ipynb`](../notebooks/05_polynomial_regression.ipynb) | Polynomial Regression |
| [`06_ridge.ipynb`](../notebooks/06_ridge.ipynb) | Ridge Regression |
| [`07_lasso.ipynb`](../notebooks/07_lasso.ipynb) | Lasso Regression |
| [`08_bayesian_ridge.ipynb`](../notebooks/08_bayesian_ridge.ipynb) | Bayesian Ridge Regression |
| [`09_decision_tree.ipynb`](../notebooks/09_decision_tree.ipynb) | Decision Tree |
| [`10_bagging.ipynb`](../notebooks/10_bagging.ipynb) | Bagging |
| [`11_random_forest.ipynb`](../notebooks/11_random_forest.ipynb) | Random Forest |
| [`12_gradient_boosting.ipynb`](../notebooks/12_gradient_boosting.ipynb) | Gradient Boosting |
| [`13_xgboost.ipynb`](../notebooks/13_xgboost.ipynb) | XGBoost |
| [`15_model_comparison.ipynb`](../notebooks/15_model_comparison.ipynb) | Comparison of all models |

PCA and clustering (notebook 14) have their own doc: [`pca_and_clustering.md`](pca_and_clustering.md). The ensemble of three models (notebook 16) also has its own: [`ensemble.md`](ensemble.md).

## What it does

Each notebook is one experiment: one model, tested in exactly the same way as the others. The comparison notebook then reads all the saved results and puts them in one table.

- Only the **training set** is used. The test set is not used in any of these notebooks; it is used once, in notebook 18.
- Scores come from **5-fold cross-validation** with the same folds for every model (see [`evaluation.md`](evaluation.md)).
- All scores are in dollars of `charges`.

## Results

All numbers are outputs of the notebooks, read from the `results` folder. Sorted by RMSE, best first.

| Model | Features | Target | R² | RMSE | MAE | Train R² |
|---|---|---|---|---|---|---|
| Lasso Regression | new | `charges` | 0.850 | 4,598 | 2,557 | 0.857 |
| Ridge Regression | new | `charges` | 0.850 | 4,602 | 2,558 | 0.857 |
| Bayesian Ridge | new | `charges` | 0.849 | 4,602 | 2,558 | 0.857 |
| Linear Regression | new | `charges` | 0.849 | 4,602 | 2,556 | 0.857 |
| XGBoost | new | `log(charges)` | 0.842 | 4,725 | 2,209 | 0.877 |
| Bagging | basic | `log(charges)` | 0.841 | 4,736 | 2,268 | 0.880 |
| Random Forest | basic | `log(charges)` | 0.840 | 4,744 | 2,264 | 0.873 |
| Gradient Boosting | new | `charges` | 0.840 | 4,752 | 2,750 | 0.875 |
| Polynomial Regression | new | `charges` | 0.839 | 4,757 | 2,748 | 0.866 |
| Decision Tree | new | `log(charges)` | 0.834 | 4,852 | 2,465 | 0.867 |

"new" means the pipeline with the four hand-made features. "basic" means encoding and scaling only.

The spread of RMSE between folds is about 700 dollars for every model.

### The main conclusions

1. **On RMSE, all ten models are tied.** The gap between best and worst is 254 dollars. The spread between folds within each model is about 700. We cannot claim any model is better than another on RMSE.
2. **Every model fails on the same rows.** In each notebook, 74 to 80 training rows are predicted more than 10,000 dollars too low. Most are non-smokers with unusually high charges. Nothing in the six features explains them. This sets a floor on RMSE of about 4,600.
3. **On MAE the models differ.** The tree ensembles with a log target are lowest (XGBoost 2,209). The linear models are at about 2,557.
4. **The log target lowers MAE but biases the predictions.** Models trained on `log(charges)` predict too low on average, by 620 to 810 dollars. Models trained on `charges` are right on average.
5. **Linear models need the hand-made features. Tree models do not.** The new features cut linear regression's RMSE from 6,297 to 4,602. Bagging and Random Forest did best on the basic features.
6. **No model is overfitting after tuning.** The gap between train R² and validation R² is 0.04 or less everywhere.

### Recommendation before the ensembles were tested: Lasso Regression

- It has the lowest RMSE, our main metric.
- Its predictions are right on average (mean residual about 4 dollars).
- It is the simplest of the top models: 9 coefficients that can each be explained.
- When models are tied on accuracy, the simpler one is the safer choice.

XGBoost is the alternative if typical-case accuracy matters more: it has the lowest MAE (2,209) and 82.5% of its predictions are within 2,000 dollars. Its predictions are about 811 dollars too low on average.

### Ensembles

Notebook 16 combined Lasso, Random Forest and XGBoost by simple averaging and by stacking. Notebook 17 averaged just Lasso and XGBoost. None beats the best single model on RMSE or MAE.

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Lasso | 0.850 | 4,598 | 2,557 |
| Ensemble: stacking (3 models) | 0.849 | 4,613 | 2,595 |
| Ensemble: average of Lasso and XGBoost | 0.849 | 4,613 | 2,312 |
| Ensemble: simple averaging (3 models) | 0.848 | 4,635 | 2,267 |
| XGBoost | 0.842 | 4,725 | 2,209 |
| Random Forest | 0.840 | 4,744 | 2,264 |

The three models' errors have a correlation of 0.97 to 0.98, so there is little for an ensemble to cancel out. The average of Lasso and XGBoost is the most balanced option: it ties Lasso on RMSE and has 87.1% of predictions within 2,000 dollars, but is about 407 dollars too low on average. See [`ensemble.md`](ensemble.md).

### Final choice

The team chose the average of Lasso and XGBoost as the final model. It was then scored once on the test set and saved (notebook 18). See [`final_model.md`](final_model.md).

Everything else in this doc describes the cross-validation experiments, which were all done before the test set was opened. The "Recommendation before the ensembles were tested" section above records that earlier stage; the final model is the average of Lasso and XGBoost.

## What each experiment found

### 04 Linear Regression

- **Settings:** none to tune. New features, target `charges`.
- **Result:** RMSE 4,602, R² 0.849. This is the baseline.
- **Learnings:** the new features cut RMSE by 27% (from 6,297). The log target makes a linear model much worse (RMSE about 8,500), because turning predictions back with `exp` stretches the errors on high charges. The largest coefficient is `smoker_bmi_30_or_more` (14,949 dollars).

### 05 Polynomial Regression

- **Settings tried:** degree 2 and 3, with and without squares. Best: degree 2, interactions only.
- **Result:** RMSE 4,757, R² 0.839. Worse than plain linear regression.
- **Learnings:** on the basic features, degree 2 raises R² from 0.722 to 0.821, so automatic products do find the interaction. But they do not match the hand-made features, because a product gives a smooth slope and cannot express the jump at a BMI of 30. Degree 3 overfits (RMSE up to 6,196). The 12 features become 78, and the coefficients become hard to interpret.

### 06 Ridge Regression

- **Settings tried:** `alpha` from 0.01 to 1,000. Best: 1.
- **Result:** RMSE 4,602, R² 0.850. The same as linear regression to within a dollar.
- **Learnings:** the penalty does not help, because linear regression was not overfitting. A large `alpha` hurts (7,361 at 1,000), which shows underfitting.

### 07 Lasso Regression

- **Settings tried:** `alpha` from 0.1 to 1,000. Best: 10.
- **Result:** RMSE 4,598, R² 0.850. The lowest RMSE, by about 4 dollars.
- **Learnings:** Lasso set three coefficients to exactly zero: `smoker_yes`, `bmi` and `age`. We expected it to drop the weak features (`sex`, `region`, `children`). It dropped the ones made redundant by our new features. A zero means "not needed once the other features are present", not "unimportant".

### 08 Bayesian Ridge Regression

- **Settings tried:** `alpha_1` and `lambda_1` at 0.000001, 0.001 and 1. Best: the defaults in practice.
- **Result:** RMSE 4,602, R² 0.849. The same as Ridge.
- **Learnings:** it estimated its own penalty strength (0.88), close to the value Ridge needed a grid search to find (1). A strong wrong prior (`lambda_1 = 1`) ruined the model (RMSE 12,098). Its uncertainty is about 4,625 dollars for everyone, so it is of limited use here.

### 09 Decision Tree

- **Settings tried:** `max_depth` 2 to 8 and unlimited, `min_samples_leaf` 1 to 40. Best: depth 6, leaf 10.
- **Result:** RMSE 4,852, R² 0.834, MAE 2,465.
- **Learnings:** the clearest example of overfitting in the project. An unlimited tree scores a training R² of 0.998 and a validation R² of 0.64. Limiting it cut RMSE by 30%. The first split is on `smoker_bmi`, so the tree found the EDA's groups by itself.

### 10 Bagging

- **Settings tried:** 50 or 200 trees, each on 50%, 80% or 100% of the rows, tree depth 4, 6 or unlimited. Best: 200 trees, 50%, depth 6.
- **Result:** RMSE 4,736, R² 0.841, MAE 2,268.
- **Learnings:** averaging 100 unlimited trees scores about 4,840, where one unlimited tree scored about 6,950. Bagging barely reacts to its settings (all 18 combinations between 4,736 and 4,870). The new features do not help.

### 11 Random Forest

- **Settings tried:** depth 4, 6, 8 or unlimited, leaf 1, 5 or 10, `max_features` 0.5 or 1.0. Best: depth 6, leaf 5, `max_features` 1.0.
- **Result:** RMSE 4,744, R² 0.840, MAE 2,264.
- **Learnings:** the best `max_features` is 1.0, which makes it the same as bagging. Hiding features at each split hurts here, because there are only 8 features and two of them (smoking, age) carry almost all the signal.

### 12 Gradient Boosting

- **Settings tried:** 100, 300 or 500 trees, learning rate 0.01, 0.05 or 0.1, depth 2, 3 or 4. Best: 100 trees, rate 0.1, depth 2.
- **Result:** RMSE 4,752, R² 0.840, MAE 2,750.
- **Learnings:** shallow trees win, because the main pattern is an interaction between two features. More and deeper trees overfit (up to 6,639). It is right on average, but its MAE is higher than the log-target models.

### 13 XGBoost

- **Settings tried:** the same grid as gradient boosting, plus `subsample` 0.8 or 1.0. Best: 500 trees, rate 0.01, depth 4, `subsample` 0.8.
- **Result:** RMSE 4,725, R² 0.842, MAE 2,209 (the lowest MAE).
- **Learnings:** its default settings overfit on a dataset this small (training R² 0.995, validation 0.79), so tuning was essential. Its extras give no clear RMSE gain over scikit-learn's gradient boosting here.

### Why CatBoost and Extra Trees are not included

The team chose to leave them out. CatBoost was dropped because it is the hardest of the boosting models to explain (ordered boosting, target-based category encoding, symmetric trees), and its main strength, handling many categories, is wasted on three small ones.

## Why it is done this way

### One notebook per model

- **Why:** each experiment can be read, run and explained alone. Results from one cannot be confused with another.

### Every notebook follows the same steps

| Step | What it does | Why |
|---|---|---|
| 1 | Explains the model in plain language | For the viva |
| 2 | Loads `train.csv` | The test set stays unused |
| 3 | First run: four versions (basic or new features, `charges` or `log(charges)`) | To see whether feature engineering and the log target help this model |
| 4 | Grid search over the main settings | The statement asks for configuration and best validation score |
| 5 | Scores of the final version | All three metrics with their spread |
| 6 | Inside the model: coefficients or feature importance | To explain what was learned |
| 7 | Residual plots from cross-validation predictions | The statement asks for residual inspection |
| 8 | Saves the result | For the comparison table |
| 9 | What we learned | The statement asks for learnings per model |

### Choosing the version by RMSE in step 3

- **Why:** a fixed, stated rule avoids picking whichever version suits a story. RMSE is the main metric.
- **Limit to know:** for the decision tree, the four versions were within 90 dollars at this stage, because the untuned tree overfits. The choice there was close to arbitrary. It does not change the conclusion.

### The log target and `TransformedTargetRegressor`

- **What it does:** trains the model on `log(charges)` and turns each prediction back into dollars with `exp`.
- **Why try it:** the EDA found `charges` right-skewed (1.52), and the log almost removes the skew (-0.09).
- **What we found:** it helps tree ensembles on MAE, hurts linear models badly on RMSE, and makes predictions too low on average. The reason for the last point: `exp` of an average of logs is close to the median, and the median of a right-skewed distribution is below its mean.

### Small grids

- **Why:** two to four settings per model, a few values each. Every notebook runs in under a minute or two, and the settings are few enough to explain.
- **Alternative rejected:** a wide random search. On this data every model hits the same floor, so a wider search would move scores by a few dollars at most.

### Residuals from `cross_val_predict`

- **Why:** each row is predicted by a model that did not see it. Residuals from a model fitted on all the training rows would look too good.

### `n_jobs` is not used in the grid search

- **Why:** running folds in parallel starts new Python processes, and those may not find our `src` folder, because the notebook adds it to the path only for itself. We did not test this. Running in one process avoids the risk and is fast enough.

## How to run them

1. Run `02_eda.ipynb` first, so that `data/train.csv` exists.
2. Install the packages: `pip install -r requirements.txt` (this includes `xgboost`).
3. Open any model notebook in VS Code, select the `idk_ml` kernel and choose **Run All**.
4. Run `15_model_comparison.ipynb` last. It reads whatever is in the `results` folder.

The model notebooks can be run in any order. Each one overwrites its own file in `results/`.

## Limits

- **Small data.** Each validation fold has about 214 rows, so scores vary by about 700 dollars of RMSE between folds.
- **The floor is in the data.** About 75 people have charges their features cannot explain. More modelling will not fix this. More features would.
- **One set of folds.** A different shuffle would give slightly different numbers.
- **Feature importance differs between libraries.** XGBoost measures it differently from scikit-learn, so the values cannot be compared directly between the two.
