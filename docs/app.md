# The Streamlit app

Code: [`app.py`](../app.py)

## What it does

The app lets a person enter six facts about themselves and see an estimate of their medical insurance charges. (The dataset does not state the period the charges cover, so the app does not call them yearly.) It also shows how the model was chosen, what it learned and how well it works.

The app **loads** the saved final model. It does not train anything.

- **Final model:** the simple average of a Lasso model and an XGBoost model. `estimate = (Lasso + XGBoost) / 2`
- **Saved in:** `models/final_model.joblib`, one file that holds both models and their preprocessing.

Every page shows this statement: the estimates are **educational predictions, not actual insurance quotations**.

## How to run it

From the project root:

```bash
streamlit run app.py
```

The app opens in the browser at `http://localhost:8501`.

- **Run it from the project root.** The saved model needs to import `src/preprocessing.py`, and Python only finds it from there.
- **If `streamlit` is not found,** use `python -m streamlit run app.py`. In the team's conda environment: `C:\Users\shubh\.conda\envs\idk_ml\python.exe -m streamlit run app.py`.
- **To stop it,** press Ctrl+C in the terminal.

## What each part shows

| Part | What it shows | Requirement it meets |
|---|---|---|
| Banner at the top | The disclaimer | State that estimates are educational, not quotations |
| Sidebar | The six inputs | An intuitive interface for entering features |
| **Estimate** tab | The estimate, the two models' parts, accuracy, what-if charts | Display the predicted charge clearly |
| **Model comparison** tab | Table and charts of every model's scores | Model comparison visualisation |
| **Inside the model** tab | Lasso coefficients, XGBoost feature importance | Feature importance / coefficients |
| **Residuals** tab | Predicted against actual, residual plot | Residual plots |
| **About and limitations** tab | The problem, data, method, intended use, limits, ethics | Explain problem, intended use and limitations |

### Sidebar

| Input | Control | Allowed values |
|---|---|---|
| Age | slider | 18 to 64 |
| Sex | two buttons | female, male |
| BMI | slider | 16.0 to 53.0 |
| Children | drop-down | 0 to 5 |
| Smoker | two buttons | no, yes |
| Region | drop-down | northeast, northwest, southeast, southwest |

There is also a small helper that works out BMI from height and weight, for people who do not know their BMI.

### Estimate tab

- **Three numbers:** the final estimate, what Lasso alone says and what XGBoost alone says. This shows the user that the estimate is an average of two models.
- **How accurate is this?** The average error on the test set and in cross-validation, and the share of test estimates within 2,000 dollars.
- **What if: smoking.** The same person as a non-smoker and as a smoker, with the difference.
- **What if: age or BMI.** A line chart of the estimate as one input changes and the rest stay fixed, with one line for smokers and one for non-smokers.

The BMI chart shows the main finding of the project: for smokers the estimate jumps at a BMI of about 30, and for non-smokers BMI makes little difference.

### Model comparison tab

A table and two bar charts of R², RMSE and MAE for the ten single models and the three ensembles. The final model is drawn in orange. The scores are from 5-fold cross-validation on the training set.

The PCA and clustering results are in a section that opens when clicked.

### Inside the model tab

- A table of the four extra features and why each was made.
- **Lasso coefficients:** how much the estimate changes when a feature goes up by one unit.
- **XGBoost feature importance:** how much each feature helped the trees reduce their error.
- The settings of both models.

### Residuals tab

The final model's scores on the test set, a plot of estimated against real charges, and a residual plot. Points are coloured by smoker.

This tab needs `data/test.csv`. See "Things to know" below.

### About and limitations tab

Plain text: the problem, the data, the five steps of the method, intended use, limitations and ethical considerations.

## Where the numbers come from

Nothing shown in the app is typed in by hand. Each number is read from a file made by a notebook, or worked out by the loaded model.

| Number | Source |
|---|---|
| The estimate and its two parts | The loaded model, for the inputs entered |
| Test and cross-validation accuracy on the Estimate tab | `models/final_model_info.json` (made by notebook 18) |
| Model comparison table and charts | `results/*.json` (made by notebooks 04 to 17) |
| Coefficients and importances | Read from inside the loaded model |
| Scores and plots on the Residuals tab | The loaded model, run on `data/test.csv` |
| Training and test row counts | `models/final_model_info.json` |

The input limits (age 18 to 64, BMI 16 to 53, children 0 to 5) are written in `app.py`. They are the ranges of the training data, found in the EDA notebook.

## Why it is built this way

### The app loads the model, it does not train it

- **Why:** the project statement requires the app to load the trained model and its preprocessing pipeline. It also means the app starts fast and always gives the same answer as the notebooks.

### One saved file holds the model and the preprocessing

- **Why:** the app passes six raw values to `model.predict`. Scaling, encoding and the extra features all happen inside the saved model. There is no preprocessing code in the app that could differ from the training code.

### Inputs are limited to the training ranges

- **Why:** the model has never seen anyone under 18 or over 64, or with a BMI far outside 16 to 53. A slider that stops at those limits prevents the user from asking for a guess the model cannot support.
- **Drop-downs for categories:** the model raises an error for a value it does not know, such as a misspelt region. A drop-down makes that impossible.

### The two parts of the estimate are shown

- **Why:** the final model is an average. Showing both parts makes that visible, and shows how far the two models agree for this person.

### Both accuracy figures are shown

- **Why:** the test-set scores came out better than the cross-validation scores, because the test set happened to contain fewer hard-to-predict people (see [`final_model.md`](final_model.md)). Showing only the test figure would overstate the accuracy. The app shows both and says real errors are likely between them.

### What-if charts

- **Why:** the project statement asks us to investigate non-linear effects and interactions. The charts show both directly: the jump at a BMI of 30 (non-linear) and the gap between the smoker and non-smoker lines (interaction).

### The Residuals tab reads the test data when the app runs

- **Why:** the plot needs the real charges of the test people, and the `data/` folder is not stored in the repository.
- **Alternative rejected:** saving the test predictions to a file in the repository. That would put a copy of part of the dataset in the repository, and the dataset should be downloaded from its source.
- **If the file is missing,** the tab shows a message and the rest of the app works.

### Charts are drawn with matplotlib

- **Why:** it is already used in every notebook, so the team knows it, and it needs no extra package.

### One file, plain top-to-bottom code

- **Why:** Streamlit runs the file from top to bottom every time the user changes an input. Writing the app in that order makes it easy to follow in the viva.
- There are five small functions: `load_model`, `load_info`, `make_person` and the two money formatters.

### `st.cache_resource` on `load_model`

- **What it is:** a line above the function that tells Streamlit to run it once and keep the result.
- **Why:** without it, the model file would be read from disk again on every click.

### `dollars` and `dollars_text`

- **Why two:** Streamlit reads text between two `$` signs as a maths formula. Inside sentences the `$` needs a backslash in front of it. `dollars_text` adds it. `dollars` is for the big number boxes, which do not have this problem.

## How it works

Streamlit runs `app.py` from top to bottom each time an input changes.

1. **Set-up.** File paths, input limits, the disclaimer text and colours.
2. **Load.** The model and its details are loaded. If either file is missing, the app shows an error and stops.
3. **Sidebar.** The six inputs are read and put into a one-row table with `make_person`.
4. **Estimate tab.** `model.predict(person)` gives the estimate. `model.named_estimators_["lasso"]` and `["xgboost"]` give the two parts. For the what-if chart, the person's row is copied once for each value of BMI or age, and the model predicts all the rows.
5. **Model comparison tab.** `load_results()` from `src/evaluation.py` reads the result files into a table.
6. **Inside the model tab.** The Lasso pipeline and the XGBoost pipeline are taken out of the loaded model. The feature names come from running the preprocessing on the current person.
7. **Residuals tab.** If `data/test.csv` exists, the model predicts the test rows and the plots are drawn.
8. **About tab.** Text only.

## How it was tested

- **Headless run.** The app was run with Streamlit's own test tool (`streamlit.testing.v1.AppTest`). It finished with no errors. The inputs were then changed (smoker, BMI 35, age chart) and it ran again with no errors.
- **Values checked.** The Residuals tab showed R² 0.927, RMSE 3,252 and MAE 1,694, the same as notebook 18.
- **Server start.** The real server was started and answered on its health check.
- **Not checked:** how the pages look in a browser. A teammate should open the app once and look through every tab before the demonstration.

## Things to know

- **Run from the project root,** or the saved model cannot be loaded.
- **The Residuals tab needs `data/test.csv`.** Run `notebooks/02_eda.ipynb` to create it. For the live demonstration, make sure this file exists on the laptop being used.
- **Re-save the model if `src/preprocessing.py` changes.** Run notebook 18 again.
- **Library versions.** The model was saved with scikit-learn 1.9.1 and xgboost 3.2.0. A machine with very different versions may fail to load it. `models/final_model_info.json` records the versions.
- **`requirements.txt` gives minimum versions,** not exact ones. If the model fails to load on another machine, install the versions listed in `final_model_info.json`.
