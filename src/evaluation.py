"""Shared scoring code for all model notebooks.

Every model is scored with the same folds and the same three metrics,
so the comparison between models is fair.

See docs/evaluation.md for the full explanation.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, cross_validate

# The results folder sits next to the src folder
RESULTS_FOLDER = Path(__file__).resolve().parent.parent / "results"


def get_folds():
    """Return the 5 folds used by every model.

    random_state=42 fixes the shuffle, so every notebook gets the same folds.
    """
    return KFold(n_splits=5, shuffle=True, random_state=42)


def evaluate_model(model, X, y):
    """Score a model with 5-fold cross-validation.

    Returns the mean and the spread (standard deviation) across the folds
    for R2, RMSE and MAE. It also returns the scores on the training part
    of each fold, which show whether the model is overfitting.
    """
    scores = cross_validate(
        model,
        X,
        y,
        cv=get_folds(),
        scoring=["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"],
        return_train_score=True,
    )

    # scikit-learn reports errors as negative numbers, so we flip the sign
    return {
        "r2_mean": scores["test_r2"].mean(),
        "r2_std": scores["test_r2"].std(),
        "rmse_mean": -scores["test_neg_root_mean_squared_error"].mean(),
        "rmse_std": scores["test_neg_root_mean_squared_error"].std(),
        "mae_mean": -scores["test_neg_mean_absolute_error"].mean(),
        "mae_std": scores["test_neg_mean_absolute_error"].std(),
        "train_r2_mean": scores["train_r2"].mean(),
        "train_rmse_mean": -scores["train_neg_root_mean_squared_error"].mean(),
    }


def save_result(file_name, model_name, kind, features, target, settings, scores):
    """Save one model's result to results/<file_name>.json.

    kind     : "model" for a main model, "supporting" for PCA and clustering
    features : which feature set was used, in words
    target   : "charges" or "log(charges)"
    settings : the model settings that gave these scores
    scores   : the dictionary returned by evaluate_model()
    """
    RESULTS_FOLDER.mkdir(exist_ok=True)

    result = {
        "model": model_name,
        "kind": kind,
        "features": features,
        "target": target,
        "settings": settings,
    }

    for name, value in scores.items():
        result[name] = float(value)

    path = RESULTS_FOLDER / (file_name + ".json")
    with open(path, "w") as file:
        # default=str turns any value json cannot store (such as numpy numbers) into text
        json.dump(result, file, indent=2, default=str)

    return path


def load_results():
    """Read every saved result file into one table."""
    rows = []
    for path in sorted(RESULTS_FOLDER.glob("*.json")):
        with open(path) as file:
            rows.append(json.load(file))

    return pd.DataFrame(rows)
