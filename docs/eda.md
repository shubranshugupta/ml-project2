# Exploratory data analysis (EDA) and the train/test split

Notebook: [`notebooks/02_eda.ipynb`](../notebooks/02_eda.ipynb)

## What it does

The notebook does two jobs.

1. **EDA.** It looks at the Kaggle data (`data/insurance.csv`) before any model is built. It checks data quality, the target, each feature, outliers, how features relate to the target, and how features work together.
2. **Split.** At the end, it splits the data 80/20, using stratified sampling on `smoker`, and saves `data/train.csv` and `data/test.csv`. Every model notebook loads these two files, so all models use the same rows.

## What we found

All numbers below are outputs of the notebook.

| Finding | Evidence | What we do about it |
|---|---|---|
| No missing values | 1,338 filled values in every column | No imputation needed |
| One duplicated row | Rows 195 and 581 are identical | Removed before the split |
| `charges` is right-skewed | Skewness 1.52, and -0.09 after a log | Try `log(charges)` as the target |
| Features are on different scales | `age` up to 64, `children` up to 5 | Scale numeric features for Ridge, Lasso and PCA |
| Three text columns | `sex`, `smoker`, `region` | One-hot encode them |
| High charges are real, not errors | 139 rows flagged, 97.8% of them smokers | Keep all rows |
| `smoker` is the strongest feature | Mean charge 32,050 against 8,434 | Expect it to dominate every model |
| `age` raises charges steadily | Spearman correlation 0.53 | Keep as numeric, try a squared term |
| `bmi` matters mainly for smokers, with a jump at 30 | Correlation with charges 0.81 for smokers, 0.08 for non-smokers | Add `smoker × bmi` interaction features |
| `sex`, `region`, `children` are weak | Correlations with charges below 0.08 | Keep them, let Lasso judge |
| Inputs are not correlated with each other | Largest value 0.27 (`bmi` and southeast) | No multicollinearity problem, PCA unlikely to help |
| Some high charges are unexplained | 91 of 1,064 non-smokers are above 15,000 | Accept as a limit, discuss in the report |

### The main finding: smoking and BMI interact

An interaction is when the effect of one feature depends on another.

| Group | People | Mean charge |
|---|---|---|
| Non-smoker, BMI under 30 | 502 | 7,977 |
| Non-smoker, BMI 30 or more | 562 | 8,843 |
| Smoker, BMI under 30 | 129 | 21,363 |
| Smoker, BMI 30 or more | 145 | 41,558 |

For non-smokers, a high BMI adds little. For smokers, it almost doubles the charge. A plain linear model gives BMI one coefficient for everyone, so it cannot capture this. This is the reason we expect interaction features, polynomial regression and tree models to beat plain linear regression.

## Why it is done this way

### EDA on the full data, split at the end

The team chose to explore all 1,338 rows and split afterwards.

- **Why:** the data is small, and plots are clearer and group counts more reliable with all rows.
- **Alternative rejected:** split first and explore only the training rows. This is stricter, because the test rows are never looked at.
- **What keeps it safe:** nothing is *fitted* in this notebook. No scaler, encoder or model learns from the test rows. Those are all fitted later on `train.csv` only. The EDA only led to general choices (try a log target, add interaction features).
- **Be ready to say this in the viva:** we looked at the test rows in plots, but never used them to fit or tune anything.

### Saving the split as files

- **Why:** if every notebook made its own split, one different seed would give different rows and the model comparison would not be fair. Two saved files remove that risk.
- **Alternative rejected:** a shared Python function that splits the data each time. It works, but files are simpler and can be checked by opening them.

### 80/20 with `random_state=42`

- **Why 80/20:** 1,069 training rows are enough for 5-fold cross-validation, and 268 test rows are enough for a stable final score.
- **Why a fixed `random_state`:** the shuffle is random. Fixing the number means the notebook gives the same split every time it is run.

### Stratified sampling on `smoker`

Stratified sampling means the rows are first divided into groups (smokers and non-smokers), and then 20% is picked at random from each group. Both sets get the same share of smokers.

- **Why:** `smoker` is the strongest feature by far, and only about one person in five smokes. In a test set of 268 rows, a few extra smokers change the mean charge noticeably, which makes test scores less fair.
- **Alternative rejected:** a plain random split. We tried it first. It gave 20.0% smokers in train and 22.4% in test, and mean charges of 13,030 and 14,272. The stratified split gives 20.5% in both, and mean charges of 13,356 and 12,973.
- **Why not stratify on more columns:** `sex`, `region` and `children` have little effect on charges, and using many columns makes the groups too small.
- **How:** one extra argument, `stratify=clean_data["smoker"]`, in `train_test_split`.

### Removing the duplicate before the split

- **Why:** if one copy lands in the training set and the other in the test set, the model is tested on a row it has already seen.

### Keeping the outliers

- **Why:** the high charges belong to smokers. They are real people, and exactly the cases a cost model must handle.
- **Alternative rejected:** removing rows outside the IQR range. It would delete 10.4% of the data and nearly half of all smokers.

### Two kinds of correlation

- **Pearson** measures straight-line relationships only.
- **Spearman** uses rank order, so it also catches relationships that rise steadily but not in a straight line.
- Showing both revealed that `age` is more important than Pearson alone suggests (0.53 against 0.30).

## How it works

| Section | Steps |
|---|---|
| 1 | Loads `data/insurance.csv`. |
| 2 | Data types, missing values, duplicates, summary of each column. |
| 3 | Mean, median and skewness of `charges`. Histograms of `charges` and `log(charges)`. |
| 4 | Histograms and skewness of `age`, `bmi`, `children`. |
| 5 | Counts and shares for `sex`, `smoker`, `region`. |
| 6 | Box plots, then the IQR rule in a loop. Looks at the flagged rows to see who they are. |
| 7 | Scatter plots and box plots of each feature against `charges`, with group means. |
| 8 | Turns categories into 0/1 columns with `pd.get_dummies`, then a correlation heatmap and a Pearson/Spearman table. |
| 9 | The age and BMI plots again, coloured by smoker. A table and bar chart of the four smoker/BMI groups. |
| 10 | Summary table of findings. |
| 11 | Drops the helper column and the duplicate, splits 80/20 stratified on `smoker`, compares train and test, saves both files and reads them back. |

## Output files

| File | Rows | Smokers | Non-smokers | Columns |
|---|---|---|---|---|
| `data/train.csv` | 1,069 | 219 | 850 | 7 (same as the original) |
| `data/test.csv` | 268 | 55 | 213 | 7 (same as the original) |

SHA-256 of the files from the team's run (a fingerprint to check your copy matches):

- `train.csv`: `637b767a6cdfc3197dc0e0e4b0068c86cb89e12192d16188059fc4f24c34303b`
- `test.csv`: `4932b1b3848005a7b4ad3a98192ac194a635065ce0b44035bed1be978d70a1bd`

The `data/` folder is git-ignored, so these files are not in the repository. Each teammate creates them by running this notebook.

## How to run it

1. Make sure `data/insurance.csv` exists (see [`dataset_selection.md`](dataset_selection.md)).
2. Open `notebooks/02_eda.ipynb` in VS Code.
3. Select the `idk_ml` conda environment as the kernel.
4. Choose **Run All**. It takes a few seconds.

The notebook reads `../data/insurance.csv`, so it must run from the `notebooks/` folder. VS Code does this by default.

## Rules for the next notebooks

- Load `data/train.csv` and `data/test.csv`. Do not split again.
- Fit scalers, encoders and models on the training set only.
- Compare and tune models with cross-validation on the training set.
- Open the test set only once, for the final model.
