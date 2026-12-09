# Ensembles

Notebooks:

- [`notebooks/16_ensemble.ipynb`](../notebooks/16_ensemble.ipynb): three models (Lasso, Random Forest, XGBoost), by simple averaging and by stacking.
- [`notebooks/17_ensemble_lasso_xgboost.ipynb`](../notebooks/17_ensemble_lasso_xgboost.ipynb): two models (Lasso, XGBoost), by simple averaging. See the section "The two-model average" below.

The sections up to "How to run it" describe notebook 16.

## What it does

An **ensemble** combines the predictions of several models into one prediction. The idea is that different models make different mistakes, and combining them lets some of those mistakes cancel out.

The notebook combines three of our tuned models in two ways and checks whether the result beats the single models.

**The three members**

| Model | Family | Features | Target | Settings (from its own notebook) |
|---|---|---|---|---|
| Lasso | linear | with new features | `charges` | `alpha = 10` |
| Random Forest | bagging of trees | basic | `log(charges)` | 300 trees, depth 6, leaf 5, `max_features = 1.0` |
| XGBoost | boosting of trees | with new features | `log(charges)` | 500 trees, rate 0.01, depth 4, `subsample = 0.8` |

**The two techniques**

| Technique | How it combines the three |
|---|---|
| **Simple averaging** (`VotingRegressor`) | The prediction is the plain average of the three predictions |
| **Stacking** (`StackingRegressor`) | A small extra model learns how much weight to give each one |

Only the training set is used, with the same 5-fold cross-validation as every other model.

## What we found

All numbers are outputs of the notebook.

| Model | R² | RMSE | MAE | Mean residual | Within 2,000 dollars |
|---|---|---|---|---|---|
| Lasso | 0.850 | 4,598 | 2,557 | 3 | 79.8% |
| Stacking | 0.849 | 4,613 | 2,595 | -21 | 80.2% |
| Simple averaging | 0.848 | 4,635 | 2,267 | 489 | 86.5% |
| XGBoost | 0.842 | 4,725 | 2,209 | 811 | 82.5% |
| Random Forest | 0.840 | 4,744 | 2,264 | 652 | 80.0% |

A positive mean residual means the model predicts too low on average.

### The ensemble does not beat the best single models

- Lasso alone has a better RMSE (4,598) than either ensemble.
- XGBoost alone has a better MAE (2,209) than either ensemble.
- Simple averaging lands between its members on both metrics.
- All the RMSE differences are tiny next to the spread between folds (about 700 dollars).

### Why: the three models make the same mistakes

- **Their residuals have a correlation of 0.97 to 0.98.** When one model is too low on a person, the other two are too low on that person by nearly the same amount.
- **72 rows are more than 10,000 dollars too low in all three models**, out of 80 that are that far off in at least one.
- An ensemble needs its members to disagree. These three are different kinds of model, but they learned the same pattern from the same six inputs and share the same blind spot.
- Averaging three predictions that are all too low gives a prediction that is too low. The averaged model still has 76 rows more than 10,000 dollars too low.

### Stacking learned to mostly copy Lasso

The final model's weights were 0.76 for Lasso, 0.18 for XGBoost and 0.06 for Random Forest. So stacking is close to Lasso with a small adjustment, and it scores like Lasso.

Random Forest is almost ignored because XGBoost already carries nearly the same information.

### Where simple averaging does well

It is the most balanced model. No single score is the best, and none is the worst.

- **Most predictions within 2,000 dollars: 86.5%**, more than any single model.
- **Less bias than the tree models:** 489 dollars too low on average, against 652 and 811.
- **Good on both groups.** Lasso is best on smokers (mean error 1,754) and worst on non-smokers (2,764). The averaged model is good on both (1,829 and 2,380).

## Should it be the final model?

| Option | For | Against |
|---|---|---|
| **Lasso** | Lowest RMSE, right on average, one simple model, easy to explain | Highest MAE of the three |
| **Simple averaging** | Most predictions within 2,000 dollars, balanced across groups | Three models instead of one, 489 dollars too low on average, no gain in RMSE |
| **Stacking** | None over Lasso | Most complex option, behaves like Lasso |

- **For accuracy alone, Lasso remains the recommendation.** It ties the ensemble on RMSE with one model instead of three.
- **Simple averaging is a fair choice** if the team values "close for most people" over the lowest RMSE and full explainability.
- **Stacking is not worth keeping.**

The team chose the average of Lasso and XGBoost (notebook 17) as the final model. It was then scored once on the test set and saved; see [`final_model.md`](final_model.md).

## Why it is done this way

### Why these three models

- **One from each family** (linear, bagging, boosting), because models of different kinds are the most likely to disagree.
- **Different features and targets**, for the same reason.
- **Left out:** Ridge, Bayesian Ridge and Linear Regression (nearly identical to Lasso), Bagging (the tuned Random Forest is the same model), Gradient Boosting (same family as XGBoost, higher MAE), Decision Tree and Polynomial (the two weakest).

### Why check the residual correlation first

- **Why:** it tells us in advance whether an ensemble can help. It also turns the result from "it did not work" into "it did not work, and here is the measured reason".

### Why simple averaging

- **Why:** nothing extra is learned, so it cannot overfit, and it can be explained in one sentence.
- **Alternative rejected: weighted averaging with hand-picked weights.** With about 1,000 rows, any weights we tuned would mostly be fitted to noise. Stacking is the principled way to learn weights, so we tested that instead.

### Why stacking uses an inner cross-validation

- **Why:** the final model must be trained on predictions for rows the three members did not see. Otherwise it would trust the member that memorises best, not the one that predicts new data best. `StackingRegressor(cv=5)` does this automatically.

### Why the final model is plain linear regression

- **Why:** its coefficients are the weights given to each member, so we can read what stacking learned.

### Why each member has its own preprocessing

- **Why:** the members do not use the same features. Random Forest takes the basic set and the other two take the new features. Each member is a complete pipeline, and the ensemble passes the six raw columns to each one.
- This also keeps the leakage rule: inside every fold, each member's scaler is fitted on that fold's training part only.

### Why the settings are written into the notebook

- **Why:** the three members are rebuilt with the best settings from notebooks 07, 11 and 13. Writing them out makes the notebook readable without opening three others. A cell prints the saved settings from the `results` folder, so the two can be checked against each other.
- **Not re-tuned.** The settings were tuned for each model alone. Tuning them again inside the ensemble would take far longer and, given how strongly the models agree, would not change the conclusion.

## How it works

| Section | Steps |
|---|---|
| 1 | Loads `train.csv`. |
| 2 | Prints the saved settings and rebuilds the three models. |
| 3 | Gets cross-validation predictions from each model, then compares their residuals: correlation table, scatter plots, shared worst rows. |
| 4 | Scores simple averaging. |
| 5 | Scores stacking, then fits it on the whole training set to read its weights. |
| 6 | One table of scores and one table of error behaviour for all five models, with charts. |
| 7 | Residual plots for the averaged model. |
| 8 | Saves both results with `"kind": "ensemble"`. |
| 9 | What we learned. |

## How to run it

1. Run `02_eda.ipynb` first, so that `data/train.csv` exists.
2. Run notebooks 07, 11 and 13 at least once, so their result files exist.
3. Open `notebooks/16_ensemble.ipynb` in VS Code, select the `idk_ml` kernel and choose **Run All**. It takes a few minutes, because stacking trains every member many times.
4. Run `15_model_comparison.ipynb` again afterwards. Its section 5 shows the ensembles next to their members.

## The two-model average (notebook 17)

### What it does

It averages just Lasso and XGBoost: `prediction = (Lasso + XGBoost) / 2`. It then compares that with Lasso alone, XGBoost alone and the three-model average.

### Why we tested it

Notebook 16 showed that Random Forest added very little. Stacking gave it a weight of 0.06, because it and XGBoost are both tree models on a log target and carry nearly the same information. Dropping it gives a simpler ensemble, so we checked whether anything is lost.

It is a separate notebook because each experiment gets its own file.

### What we found

All numbers are outputs of the notebook.

| Model | R² | RMSE | MAE | Mean residual | Within 2,000 dollars | Error, smokers | Error, non-smokers |
|---|---|---|---|---|---|---|---|
| Lasso | 0.850 | 4,598 | 2,557 | 3 | 79.8% | 1,754 | 2,764 |
| XGBoost | 0.842 | 4,725 | 2,209 | 811 | 82.5% | 2,174 | 2,218 |
| Average of 2 | 0.849 | 4,613 | 2,312 | 407 | 87.1% | 1,687 | 2,473 |
| Average of 3 | 0.848 | 4,635 | 2,267 | 489 | 86.5% | 1,829 | 2,380 |

- **Dropping Random Forest costs nothing.** The two averages are equal in practice. Every difference between them is far smaller than the spread between folds. The simpler one is the better choice.
- **Against Lasso alone, RMSE is tied** (a 15 dollar difference against a spread of about 700).
- **MAE is 245 dollars lower than Lasso's.** That is about the size of the spread of MAE between folds, so it is a real but modest gain.
- **87.1% of predictions are within 2,000 dollars**, the highest share of any model we tested.
- **It is better than Lasso for both smokers and non-smokers.**
- **The cost is bias.** It is about 407 dollars too low on average. Averaging with Lasso halves XGBoost's bias of 811 but does not remove it.
- **The shared failures remain.** 77 rows are still more than 10,000 dollars too low. The residuals of Lasso and XGBoost have a correlation of 0.974.

### Which should be the final model?

| If the priority is... | Choose |
|---|---|
| The simplest model to explain, and estimates that are right on average | Lasso |
| Being close for as many people as possible | Average of Lasso and XGBoost |

Both are defensible, and they are tied on RMSE, our main metric. Of the ensembles, the two-model average is the one to use: it matches the three-model average with one model fewer, and stacking only copies Lasso.

### How to run it

Open `notebooks/17_ensemble_lasso_xgboost.ipynb` in VS Code, select the `idk_ml` kernel and choose **Run All**. It takes about a minute. Then run `15_model_comparison.ipynb` again.
