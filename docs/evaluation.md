# Shared scoring code

Code: [`src/evaluation.py`](../src/evaluation.py)

## What it does

It holds the scoring code that every model notebook uses. Four small functions:

| Function | What it does |
|---|---|
| `get_folds()` | Returns the 5 folds used for cross-validation |
| `evaluate_model(model, X, y)` | Scores a model with cross-validation and returns R², RMSE and MAE |
| `save_result(...)` | Saves one model's scores and settings to `results/<name>.json` |
| `load_results()` | Reads every saved result file into one table |

## Why it is done this way

### One shared file

- **Why:** the project statement asks for one consistent validation strategy. If each notebook wrote its own scoring code, a small difference (a different number of folds, a different seed) would make the comparison unfair. With one shared function, that cannot happen.

### 5-fold cross-validation

**Cross-validation** means the training set is cut into 5 parts (folds). The model is trained on 4 parts and scored on the fifth. This is repeated 5 times, so every part is the scoring part once. The 5 scores are averaged.

- **Why not one train/validation split:** with about 1,000 rows, one validation set of 200 rows gives a score that depends a lot on which rows landed in it. Averaging over 5 folds is steadier, and it also shows how much the score varies.
- **Why 5 and not 10:** each fold has about 214 rows. With 10 folds each would have about 107, and each score would be noisier.
- **Why `shuffle=True, random_state=42`:** the rows are shuffled before being cut, and the fixed number makes the shuffle the same every time. Every model sees exactly the same folds.

### Three metrics

| Metric | What it tells us |
|---|---|
| **R²** | The share of the variation in charges the model explains. No units. 1 is perfect |
| **RMSE** | The typical error in dollars. Large errors count more, because errors are squared |
| **MAE** | The average error in dollars. Every dollar of error counts the same |

RMSE is our main metric, because badly under-estimating an expensive case is the costly mistake. MAE is the tie-breaker.

### Training scores are returned too

- **Why:** comparing the score on the training part of each fold with the score on the validation part shows overfitting. A model with a training R² of 0.998 and a validation R² of 0.64 has memorised its training rows.

### Results saved as JSON files

- **Why:** the comparison table must contain only numbers produced by code. Each notebook saves its own result, and the comparison notebook reads the files. No number is copied by hand.
- **Why JSON and not CSV:** the project's `.gitignore` ignores all `.csv` files, so CSV results would not be committed. JSON files are small and can be read in any text editor.

### Scores are always in dollars

Some models are trained on `log(charges)`. Their predictions are turned back into dollars before scoring, so every model is compared on the same scale.

## How it works

`evaluate_model` calls scikit-learn's `cross_validate` with the folds from `get_folds()`. Scikit-learn reports errors as negative numbers (so that "higher is better" always holds), so the function flips the sign. It returns a dictionary:

| Key | Meaning |
|---|---|
| `r2_mean`, `r2_std` | Mean and spread of R² across the 5 folds |
| `rmse_mean`, `rmse_std` | Mean and spread of RMSE |
| `mae_mean`, `mae_std` | Mean and spread of MAE |
| `train_r2_mean`, `train_rmse_mean` | Scores on the training part of each fold |

The spread is the standard deviation of the 5 fold scores.

`save_result` writes a file like this:

```json
{
  "model": "Lasso Regression",
  "kind": "model",
  "features": "with new features",
  "target": "charges",
  "settings": {"model__alpha": 10},
  "r2_mean": 0.85,
  "rmse_mean": 4598.3
}
```

`kind` is `"model"` for the ten main models and `"supporting"` for PCA and clustering.

## How to use it

```python
import sys
sys.path.append("..")
from src.evaluation import get_folds, evaluate_model, save_result

scores = evaluate_model(model, X_train, y_train)
print(scores["rmse_mean"])
```

The `model` passed in must be a pipeline that includes the preprocessing. Scikit-learn then re-fits the scaler inside every fold, on that fold's training part only. Passing already-scaled data would be a leak.
