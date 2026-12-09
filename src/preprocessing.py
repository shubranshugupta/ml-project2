"""Preprocessing and feature engineering for the insurance data.

The model notebooks and the Streamlit app all import from this file,
so every model gets exactly the same preprocessing.

See docs/preprocessing.md for the full explanation.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "charges"

# The six input columns in the raw data
NUMERIC_COLUMNS = ["age", "bmi", "children"]
CATEGORY_COLUMNS = ["sex", "smoker", "region"]

# The values each category column can take.
# The first value in each list is the one dropped by the encoder.
CATEGORY_VALUES = [
    ["female", "male"],
    ["no", "yes"],
    ["northeast", "northwest", "southeast", "southwest"],
]

# New columns made by add_features()
NEW_NUMERIC_COLUMNS = ["age_squared", "smoker_bmi"]
NEW_FLAG_COLUMNS = ["bmi_30_or_more", "smoker_bmi_30_or_more"]


def add_features(data):
    """Add the four new feature columns and return a new table.

    Every new column is worked out from the same row only.
    Nothing is learned from the data, so this step cannot leak.
    """
    data = data.copy()

    is_smoker = (data["smoker"] == "yes").astype(int)
    is_bmi_30_or_more = (data["bmi"] >= 30).astype(int)

    # Lets a linear model bend the age line into a curve
    data["age_squared"] = data["age"] ** 2

    # 1 if the person is obese by the medical definition (bmi of 30 or more)
    data["bmi_30_or_more"] = is_bmi_30_or_more

    # bmi for smokers, 0 for non-smokers: gives smokers their own bmi slope
    data["smoker_bmi"] = is_smoker * data["bmi"]

    # 1 only for smokers with a bmi of 30 or more: the high-cost group
    data["smoker_bmi_30_or_more"] = is_smoker * is_bmi_30_or_more

    return data


def build_preprocessor(use_new_features=True):
    """Return a preprocessing pipeline that has not been fitted yet.

    use_new_features=False : scale the numeric columns and encode the categories.
    use_new_features=True  : first add the four new features, then do the same.

    Call .fit() on training data only.
    """
    numeric_columns = list(NUMERIC_COLUMNS)
    flag_columns = []

    if use_new_features:
        numeric_columns = numeric_columns + NEW_NUMERIC_COLUMNS
        flag_columns = list(NEW_FLAG_COLUMNS)

    # Each entry is (name, what to do, which columns)
    column_steps = [
        ("numeric", StandardScaler(), numeric_columns),
        ("category", OneHotEncoder(categories=CATEGORY_VALUES, drop="first", sparse_output=False), CATEGORY_COLUMNS),
    ]

    if use_new_features:
        # The 0/1 flag columns are already on a 0 to 1 scale, so they pass through unchanged
        column_steps.append(("flag", "passthrough", flag_columns))

    columns = ColumnTransformer(column_steps, verbose_feature_names_out=False)

    steps = []
    if use_new_features:
        steps.append(("new_features", FunctionTransformer(add_features)))
    steps.append(("columns", columns))

    preprocessor = Pipeline(steps)

    # Give back a pandas table with column names, not a bare array
    preprocessor.set_output(transform="pandas")

    return preprocessor
