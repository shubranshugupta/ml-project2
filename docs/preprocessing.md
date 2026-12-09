# Data preprocessing and feature engineering

- Code: [`src/preprocessing.py`](../src/preprocessing.py)
- Notebook: [`notebooks/03_preprocessing.ipynb`](../notebooks/03_preprocessing.ipynb)

## What it does

**Preprocessing** gets the data into a form the models can use. **Feature engineering** creates new columns from the existing ones to help the models.

- `src/preprocessing.py` holds the real code. The model notebooks and the Streamlit app import it, so every model gets the same preprocessing.
- The notebook explains each step, shows it working, and tests whether the new features help.

The pipeline takes the six raw input columns and gives back a table of numbers:

| Version | Columns out | What it contains |
|---|---|---|
| Basic (`use_new_features=False`) | 8 | 3 scaled numeric columns, 5 encoded columns |
| With new features (`use_new_features=True`) | 12 | The same 8, plus 4 new features |

## How each EDA finding is handled

| EDA finding | What we do |
|---|---|
| No missing values | No imputation. The notebook re-checks the training and test sets |
| One duplicated row | Already removed before the split |
| High charges are real people, mostly smokers | Keep all rows |
| `sex`, `smoker`, `region` are text | One-hot encoding |
| Features are on different scales | Standardise the numeric columns |
| `bmi` matters mainly for smokers, with a jump at 30 | New features `bmi_30_or_more`, `smoker_bmi`, `smoker_bmi_30_or_more` |
| `age` may not act in a straight line | New feature `age_squared` |
| `sex`, `region`, `children` are weak | Keep them. Lasso decides later |
| `charges` is right-skewed | Log target is compared in the model notebooks |

## The new features

| Feature | How it is made | Why |
|---|---|---|
| `age_squared` | `age × age` | Lets a linear model bend the age line into a curve |
| `bmi_30_or_more` | 1 if `bmi` is 30 or more, else 0 | The BMI effect for smokers is a jump at 30, not a slope |
| `smoker_bmi` | `bmi` for smokers, 0 for non-smokers | Gives smokers their own BMI slope |
| `smoker_bmi_30_or_more` | 1 only for smokers with a `bmi` of 30 or more | Marks the highest-cost group |

Correlation with `charges` on the training set (from the notebook):

| Column | Correlation |
|---|---|
| `bmi` | 0.180 |
| `bmi_30_or_more` | 0.185 |
| `smoker_bmi` | 0.836 |
| `smoker_bmi_30_or_more` | 0.811 |
| `age` | 0.289 |
| `age_squared` | 0.291 |

BMI alone is weak. BMI combined with smoking is strong. This is the interaction found in the EDA.

## Do the new features help?

The notebook tests this with plain linear regression and 5-fold cross-validation on the training set. The test set is not used.

| Version | R² | RMSE | MAE |
|---|---|---|---|
| Basic | 0.722 (± 0.036) | 6,297 (± 629) | 4,393 (± 357) |
| With new features | 0.849 (± 0.039) | 4,602 (± 678) | 2,556 (± 242) |

The number after ± is the standard deviation across the five folds.

The new features raise R² by about 0.13 and cut the average error (MAE) by over 40%. The gain is much larger than the spread between folds, so it is not chance.

This is one model only. Whether tree models gain as much is tested in the model notebooks. We expect less, because trees can find interactions by themselves.

## Why it is done this way

### Code in `src/`, not only in the notebook

- **Why:** the Streamlit app must load the saved pipeline. A saved pipeline remembers `add_features` by the name of the file it came from. If the function lived inside a notebook, the app could not find it.
- **Also:** one shared file means no model notebook can accidentally preprocess the data differently.

### One-hot encoding, with the first value dropped

- **Why one-hot:** regions have no order, so each one gets its own 0/1 column.
- **Why drop one:** if `sex_male` is 0 the person must be female, so a `sex_female` column adds nothing. Keeping both gives linear regression two columns that always add up to 1, and it cannot find one clear set of coefficients.
- **Alternative rejected: label encoding** (northeast = 0, northwest = 1, ...). It would tell a linear model that one region is "three times" another, which has no meaning.
- **Category values are written out in the code.** This guarantees the same columns in the same order in every cross-validation fold and in the app.

### Standardising the numeric columns

- **Why:** Ridge and Lasso penalise large coefficients, and PCA looks for the widest spread. Both are unfair to features unless they share a scale.
- **Trees do not need it,** but it does them no harm, so one pipeline serves all models.
- **Alternative rejected: min-max scaling.** It depends on the single smallest and largest values, so one extreme BMI would squeeze everyone else together.
- **The 0/1 flag columns are not scaled.** They are already on a 0 to 1 scale.

### Hand-made interaction features

- **Why:** a plain linear model gives BMI one coefficient for everyone. It cannot give BMI a big effect for smokers and a small one for non-smokers unless we hand it that as a column.
- **Alternative: `PolynomialFeatures`,** which makes every product of every pair of features automatically. That is the Polynomial Regression model in the project list, and it is tested in the model notebooks. Here we add only the few features the EDA pointed to, which keeps the model easy to explain.

### The BMI cut-off of 30

- **Why 30:** it is the standard medical definition of obesity. It is a fixed rule from outside our data, not a number we tuned to get a better score.

### No outlier removal

- **Why:** the high charges belong to smokers. They are real, and they are the cases a cost model must handle. Removing them would improve the scores while making the model worse for the people who matter most.

### No feature selection by hand

- **Why:** there are only six inputs. Lasso can shrink a weak feature's coefficient to zero, so we let the model show which ones matter, with evidence.

### No saved pre-processed CSV files

- **Why:** in cross-validation the scaler must be re-fitted inside each fold, using only that fold's training part. Data scaled once with all the training rows would let each fold see a little of the others. So the models receive the pipeline, not pre-scaled data.

### The target is left alone

- **Why:** whether to predict `charges` or `log(charges)` is a modelling choice, and must be compared with the same cross-validation as the models. It belongs in the model notebooks.

## Why there is no leakage

Leakage means the model gets information it should not have.

- **The new features** are worked out from each row's own inputs. No average or other number is learned from the data, and `charges` is never used.
- **The scaler** learns its means from the training set only. The notebook proves this in section 7: the means stored in the scaler match the training means exactly, and the test set means after scaling are close to 0 but not exactly 0.
- **The encoder** uses a fixed list of category values, so it learns nothing from the data at all.

## How it works

### `src/preprocessing.py`

| Name | What it is |
|---|---|
| `NUMERIC_COLUMNS`, `CATEGORY_COLUMNS` | The raw input column names |
| `CATEGORY_VALUES` | The values each category can take. The first in each list is the one dropped |
| `add_features(data)` | Copies the table, adds the four new columns, returns it |
| `build_preprocessor(use_new_features=True)` | Returns a pipeline that has not been fitted yet |

Steps inside the pipeline:

1. **`new_features`** (only when `use_new_features=True`): calls `add_features`.
2. **`columns`**: a `ColumnTransformer`, which applies a different step to different columns.
   - `numeric`: `StandardScaler` on `age`, `bmi`, `children` (plus `age_squared` and `smoker_bmi`).
   - `category`: `OneHotEncoder` on `sex`, `smoker`, `region`.
   - `flag`: `bmi_30_or_more` and `smoker_bmi_30_or_more` pass through unchanged.

The output is a pandas table with column names.

### The notebook

| Section | Steps |
|---|---|
| 1 | Loads `train.csv` and `test.csv`, separates inputs (`X`) from the target (`y`). |
| 2 | Checks for missing values and duplicates. |
| 3 | Shows one-hot encoding on its own. |
| 4 | Shows scaling on its own, before and after. |
| 5 | Adds the new features and checks how each relates to `charges`. |
| 6 | Builds the full pipeline, fits it on the training set, transforms both sets. |
| 7 | Proves the scaler learned from the training set only. |
| 8 | Cross-validates linear regression with and without the new features. |
| 9 | Summary and instructions for the model notebooks. |

## How to run it

1. Run `notebooks/02_eda.ipynb` first, so that `data/train.csv` and `data/test.csv` exist.
2. Open `notebooks/03_preprocessing.ipynb` in VS Code.
3. Select the `idk_ml` conda environment as the kernel.
4. Choose **Run All**. It takes a few seconds.

The notebook must run from the `notebooks/` folder (the VS Code default), because it reads `../data/` and imports from `../src/`.

## How to use it in a model notebook

```python
import sys
sys.path.append("..")
from src.preprocessing import build_preprocessor

from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate

model = Pipeline([
    ("preprocess", build_preprocessor(use_new_features=True)),
    ("model", Ridge()),
])

folds = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(model, X_train, y_train, cv=folds, scoring="r2")
```

Rules:

- Always put the preprocessor and the model in one `Pipeline`, and pass it the raw columns.
- Use the same folds for every model: `KFold(n_splits=5, shuffle=True, random_state=42)`.
- Do not use the test set until the final model is chosen.

## Things to know

- **`age` and `age_squared` are nearly copies** (correlation 0.988). In plain linear regression this can make the two age coefficients unstable. Ridge and Lasso are designed to handle it.
- **The app needs `src/` on its path.** A saved pipeline can only be loaded where `src.preprocessing` can be imported. Running `streamlit run app.py` from the project root does this.
