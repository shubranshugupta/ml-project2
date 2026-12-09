# Dataset selection

Notebook: [`notebooks/01_dataset_selection.ipynb`](../notebooks/01_dataset_selection.ipynb)

## What it does

The project statement gives no dataset. We must pick one, verify it and justify the choice. This notebook is the evidence for our choice: the **Kaggle Medical Cost Personal Dataset** (`data/insurance.csv`), with `charges` as the regression target.

It covers two parts of the statement:

- **Dataset identification and problem formulation**: source, target, input features, number of records, feature types, assumptions and transformations.
- **Dataset selection and verification checklist**: exact version used, target compatibility, leakage, mirrors, licence.

The notebook trains no model and changes no data. It only reads the files and reports on them.

## Why it is done this way

### Why compare against MEPS at all

The statement suggests two datasets: Kaggle Medical Cost and MEPS. Saying "we picked Kaggle" is not a justification unless we show what was wrong with the other option. So the notebook runs the same checks on both and puts the results side by side.

### Why Kaggle was chosen

All numbers below are outputs of the notebook.

| Check | Kaggle Medical Cost | MEPS 2022 (HC-243) |
|---|---|---|
| Rows | 1,338 | 22,431 |
| Columns | 7 | 1,420 |
| Target | `charges` | `TOTEXP22` |
| What the target measures | medical costs billed to health insurance | total healthcare expenditure, all payers |
| Target rows equal to zero | 0.0% | 15.1% |
| Target skewness | 1.52 | 18.14 |
| Missing values in the input features | 0.0% | up to 40.8% of adults (BMI) |
| Columns to screen for leakage | 0 | at least 263 |

The reasons, most important first:

1. **The target matches the problem.** Problem 4.8 asks for *medical insurance charges*. Kaggle `charges` is that. MEPS `TOTEXP22` is labelled "TOTAL HEALTH CARE EXP 22", which is spending by every payer, and the statement itself warns this is not the same thing.
2. **The target suits regression.** `charges` is continuous and always positive. 15.1% of MEPS rows have a target of exactly zero and its skewness is 18.14, which calls for a two-part model that is not in the statement's model list.
3. **No leakage risk.** The six Kaggle features describe the person before any cost occurs. In MEPS, ten payer columns add up to the target in every row to within 4 dollars, and 258 columns in total follow the spending naming pattern. All would have to be found and removed by hand.
4. **Clean data.** Kaggle has no missing values. MEPS adult BMI (`ADBMI42`) is missing for 40.8% of adults.
5. **The features fit the task.** Age, BMI and smoking status are where non-linear effects and interactions are expected.
6. **The statement itself suggests it.**

### Alternatives rejected

- **MEPS 2022 as the main dataset.** Rejected for the reasons above. It is larger and comes from a real survey, but its target answers a different question.
- **MEPS 2023 (HC-251).** Rejected first: the notebook searches for BMI columns and finds none in the 2023 file.
- **Combining Kaggle and MEPS.** Rejected because the targets measure different things, so the rows cannot be stacked.
- **Counting other copies of the Kaggle file as extra datasets.** Not allowed. The statement says mirrors are not independent datasets.

### Limitations we accept

- **Size.** 1,338 rows is small (223 records per feature). Scores will vary between cross-validation folds, so later notebooks must report the spread, not only the mean.
- **Origin.** The data comes from the textbook *Machine Learning with R* by Brett Lantz. It is not a real insurer's records and the year is not documented.
- **Few features.** Six inputs cannot capture medical history, income or plan type.
- **One duplicated row** (rows 195 and 581). Preprocessing decides what to do with it.

### Design choices in the code

- **SHA-256 hash in the version record.** A teammate can confirm they have exactly the same file by comparing hashes.
- **`convert_categoricals=False` when reading MEPS.** This keeps the raw numeric codes, so the negative missing codes (-1, -7, -8, -15) stay visible and can be counted.
- **Missing values counted for adults as well as all rows.** The MEPS BMI and smoking questions are only asked of adults. Counting children as missing would overstate the problem: smoking looks 21.3% missing over all rows but is 1.6% missing among adults.
- **The comparison table is built from variables**, not typed in, so it cannot drift from the cells above it.
- **No plots beyond the two target histograms.** Detailed EDA belongs in the EDA notebook.

## How it works

| Section | Steps |
|---|---|
| 1 | Restates what the statement asks for and loads the three files. `find_repo_root()` walks up from the current folder until it finds `data/insurance.csv`, so the notebook runs from any folder. |
| 2 | Builds the version record: file name, size, rows, columns, target, date saved on disk, source URL, SHA-256. |
| 3 | Kaggle: first rows, a table of feature types and missing values, the duplicate check, a summary and histogram of `charges`. |
| 4 | MEPS 2022: size, summary and histogram of `TOTEXP22`, the matching variable for each Kaggle feature with its share of negative codes, and the leakage checks (payer columns summed against the target, count of spending columns, correlation of usage counts with the target). |
| 5 | Searches both MEPS files for BMI columns. |
| 6 | Collects the computed values into one comparison table. |
| 7 | States the decision, the reasons and the limitations. |
| 8 | States the problem formulation and prints the record and feature counts. |

## How to run it

1. Put the data in place (the `data/` folder is git-ignored, so each teammate downloads it):
   - `data/insurance.csv` from https://www.kaggle.com/datasets/mirichoi0218/insurance
   - `data/meps/h243.dta` from the Stata download of HC-243 at https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243
   - `data/meps/h251.dta` from the Stata download of HC-251 on the same site
2. Open `notebooks/01_dataset_selection.ipynb` in VS Code.
3. Select the `idk_ml` conda environment as the kernel.
4. Choose **Run All**. It takes under a minute; most of that is reading the two MEPS files.

Compare the SHA-256 values in section 2 with the ones saved in the notebook. If they differ, your copy of the data is not the one the team used.

## Open items for the team

- **Access date.** The files on disk are dated 2026-11-11. Confirm this is the download date before quoting it in the report.
- **Licence.** Check the licence shown on the Kaggle page and the MEPS data use terms, and record them in the report. The notebook cannot verify these.
- **`children` in MEPS.** No direct matching column was identified. This was not searched exhaustively, so say "not identified", not "does not exist".
