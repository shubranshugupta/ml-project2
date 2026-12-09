"""Streamlit app: Personal Medical Insurance Cost Estimation.

Run it from the project root with:

    streamlit run app.py

The app loads the saved final model. It does not train anything.
See docs/app.md for the full explanation.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.evaluation import load_results

# ---------------------------------------------------------------------------
# Files the app reads
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "final_model.joblib"
INFO_PATH = ROOT / "models" / "final_model_info.json"
TEST_DATA_PATH = ROOT / "data" / "test.csv"

FINAL_MODEL_NAME = "Ensemble: average of Lasso and XGBoost"

# Input limits. These are the ranges covered by the training data,
# so the app does not ask the model about people it has never seen.
AGE_MIN = 18
AGE_MAX = 64
BMI_MIN = 16.0
BMI_MAX = 53.0
CHILDREN_MAX = 5

REGIONS = ["northeast", "northwest", "southeast", "southwest"]

DISCLAIMER = (
    "**Educational prediction only.** The estimates in this app come from a "
    "student machine learning project. They are **not actual insurance quotations** "
    "and must not be used to make insurance, medical or financial decisions."
)

COLOR_MAIN = "#8DA0CB"
COLOR_FINAL = "#FC8D62"
COLOR_SMOKER = "#D95F02"
COLOR_NON_SMOKER = "#1B9E77"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

# st.cache_resource makes Streamlit load the model once and reuse it.
# Without it, the model would be read from disk on every click.
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    with open(INFO_PATH) as file:
        return json.load(file)


def make_person(age, sex, bmi, children, smoker, region):
    """Put the six inputs into a one-row table, the form the model expects."""
    return pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }])


def dollars(value):
    """Format a number as dollars, for example $8,535. Used in the big number boxes."""
    return "${:,.0f}".format(value)


def dollars_text(value):
    """The same, for use inside sentences.

    Streamlit reads text between two $ signs as a maths formula,
    so inside sentences the $ sign needs a backslash in front of it.
    """
    return "\\${:,.0f}".format(value)


# ---------------------------------------------------------------------------
# Page set-up
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Medical Insurance Cost Estimation", page_icon="🏥", layout="wide")

st.title("Personal Medical Insurance Cost Estimation")
st.caption("AIT511 Machine Learning, Course Project II, IIIT Bangalore")

# The disclaimer is shown at the top of every page
st.warning(DISCLAIMER)

if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error(
        "The saved model was not found. Run notebooks/18_final_test_evaluation.ipynb "
        "to create models/final_model.joblib, then start the app again from the project root."
    )
    st.stop()

model = load_model()
info = load_info()

# ---------------------------------------------------------------------------
# Sidebar: the six inputs
# ---------------------------------------------------------------------------

st.sidebar.header("About the person")

age = st.sidebar.slider("Age", AGE_MIN, AGE_MAX, 40)
sex = st.sidebar.radio("Sex", ["female", "male"], horizontal=True)
bmi = st.sidebar.slider("BMI (body mass index)", BMI_MIN, BMI_MAX, 28.0, step=0.1)

with st.sidebar.expander("Do not know the BMI? Work it out here"):
    height_cm = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=1.0)
    weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=1.0)
    height_m = height_cm / 100
    worked_out_bmi = weight_kg / (height_m * height_m)
    st.markdown("BMI = weight / height² = **{:.1f}**".format(worked_out_bmi))
    st.caption("Move the BMI slider above to this value.")

children = st.sidebar.selectbox("Number of children covered", list(range(0, CHILDREN_MAX + 1)))
smoker = st.sidebar.radio("Smoker", ["no", "yes"], horizontal=True)
region = st.sidebar.selectbox("Region (United States)", REGIONS)

st.sidebar.caption(
    "The sliders are limited to the ranges in the training data: "
    "ages 18 to 64 and BMI 16 to 53."
)

person = make_person(age, sex, bmi, children, smoker, region)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_estimate, tab_compare, tab_inside, tab_residuals, tab_about = st.tabs([
    "Estimate",
    "Model comparison",
    "Inside the model",
    "Residuals",
    "About and limitations",
])

# ------------------------------------------------------------------ Estimate
with tab_estimate:
    prediction = model.predict(person)[0]

    # The final model is the average of two models. We also get each part.
    lasso_part = model.named_estimators_["lasso"].predict(person)[0]
    xgboost_part = model.named_estimators_["xgboost"].predict(person)[0]

    st.subheader("Estimated yearly medical charges")

    left, middle, right = st.columns(3)
    left.metric("Estimate", dollars(prediction))
    middle.metric("Lasso model alone", dollars(lasso_part))
    right.metric("XGBoost model alone", dollars(xgboost_part))

    st.markdown(
        "The estimate is the plain average of the two models: ({} + {}) / 2.".format(
            dollars_text(lasso_part), dollars_text(xgboost_part)
        )
    )

    st.dataframe(person, hide_index=True, width="stretch")

    test_scores = info["test_scores"]
    cv_scores = info["cross_validation_scores"]

    st.markdown("#### How accurate is this?")
    st.markdown(
        "- On the {} people in the test set, the average error was {} and {:.0%} of the estimates "
        "were within \\$2,000 of the real charge.".format(
            info["test_rows"], dollars_text(test_scores["mae"]), test_scores["share_within_2000"]
        )
    )
    st.markdown(
        "- In cross-validation on the training data, the average error was {}. "
        "The test set turned out to be an easier sample, so expect real errors "
        "between the two figures.".format(dollars_text(cv_scores["mae"]))
    )
    st.markdown(
        "- For a small share of people the real charge is far higher than any estimate. "
        "Their costs come from things the six inputs do not capture, such as medical history."
    )

    st.divider()

    # ---- What if: smoker against non-smoker
    st.subheader("What if: smoking")

    person_non_smoker = make_person(age, sex, bmi, children, "no", region)
    person_smoker = make_person(age, sex, bmi, children, "yes", region)

    estimate_non_smoker = model.predict(person_non_smoker)[0]
    estimate_smoker = model.predict(person_smoker)[0]

    left, middle, right = st.columns(3)
    left.metric("Same person, non-smoker", dollars(estimate_non_smoker))
    middle.metric("Same person, smoker", dollars(estimate_smoker))
    right.metric("Difference", dollars(estimate_smoker - estimate_non_smoker))

    # ---- What if: change one input and keep the rest
    st.subheader("What if: age or BMI")
    st.write(
        "The chart changes one input and keeps everything else as entered. "
        "It shows two things the project set out to study: effects that are not straight lines, "
        "and inputs that work together."
    )

    vary = st.radio("Input to change", ["BMI", "Age"], horizontal=True)

    if vary == "BMI":
        values = np.arange(BMI_MIN, BMI_MAX + 0.5, 0.5)
        column = "bmi"
        current_value = bmi
    else:
        values = np.arange(AGE_MIN, AGE_MAX + 1)
        column = "age"
        current_value = age

    # One row per value, once as a non-smoker and once as a smoker
    rows_non_smoker = pd.concat([person_non_smoker] * len(values), ignore_index=True)
    rows_non_smoker[column] = values
    rows_smoker = pd.concat([person_smoker] * len(values), ignore_index=True)
    rows_smoker[column] = values

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(values, model.predict(rows_non_smoker), color=COLOR_NON_SMOKER, label="non-smoker")
    ax.plot(values, model.predict(rows_smoker), color=COLOR_SMOKER, label="smoker")
    ax.axvline(current_value, color="grey", linestyle="--", label="value entered")
    ax.set_xlabel(vary)
    ax.set_ylabel("estimated charges (dollars)")
    ax.set_title("Estimated charges as " + vary + " changes")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    if vary == "BMI":
        st.caption(
            "For smokers the estimate jumps at a BMI of about 30, the medical definition of obesity. "
            "For non-smokers BMI makes little difference. This is the interaction found in the data analysis."
        )
    else:
        st.caption(
            "Charges rise with age for both groups. The smoker line sits far above the non-smoker line at every age."
        )

    st.warning(DISCLAIMER)

# ---------------------------------------------------------- Model comparison
with tab_compare:
    st.subheader("All the models we tried")
    st.write(
        "Every model was scored the same way: 5-fold cross-validation on the training set, "
        "with the same folds. The test set was not used to choose the model."
    )

    results = load_results()
    compared = results[results["kind"].isin(["model", "ensemble"])].copy()
    compared = compared.sort_values("rmse_mean").reset_index(drop=True)

    table = pd.DataFrame({
        "Model": compared["model"],
        "R²": compared["r2_mean"].round(3),
        "RMSE": compared["rmse_mean"].round(0),
        "RMSE spread": compared["rmse_std"].round(0),
        "MAE": compared["mae_mean"].round(0),
        "MAE spread": compared["mae_std"].round(0),
    })
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown(
        "- **R²**: the share of the variation in charges the model explains. Higher is better.\n"
        "- **RMSE**: the typical error in dollars, with large errors counted more heavily. Lower is better.\n"
        "- **MAE**: the average error in dollars. Lower is better.\n"
        "- **Spread**: how much the score changed between the five folds."
    )

    colors = []
    for name in compared["model"]:
        if name == FINAL_MODEL_NAME:
            colors.append(COLOR_FINAL)
        else:
            colors.append(COLOR_MAIN)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].barh(compared["model"], compared["rmse_mean"], xerr=compared["rmse_std"], capsize=3, color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("RMSE (lower is better)")
    axes[0].set_title("RMSE from cross-validation")

    axes[1].barh(compared["model"], compared["mae_mean"], xerr=compared["mae_std"], capsize=3, color=colors)
    axes[1].invert_yaxis()
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("MAE (lower is better)")
    axes[1].set_title("MAE from cross-validation")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Orange is the final model. The black lines show the spread between folds.")

    rmse_gap = compared["rmse_mean"].max() - compared["rmse_mean"].min()
    typical_spread = compared["rmse_std"].mean()

    st.markdown("#### What this shows")
    st.markdown(
        "- On RMSE the models are effectively tied. The gap between the best and the worst is {}, "
        "while each model's RMSE changes by about {} from fold to fold.".format(
            dollars_text(rmse_gap), dollars_text(typical_spread)
        )
    )
    st.markdown(
        "- The models differ more on MAE. The final model averages a linear model (Lasso) "
        "with a tree model (XGBoost) to get a low RMSE and a low MAE together."
    )
    st.markdown(
        "- Every model misses the same small group of people, whose high charges "
        "cannot be explained by the six inputs."
    )

    with st.expander("PCA and clustering (supporting techniques)"):
        supporting = results[results["kind"] == "supporting"].sort_values("rmse_mean")
        supporting_table = pd.DataFrame({
            "Technique": supporting["model"],
            "R²": supporting["r2_mean"].round(3),
            "RMSE": supporting["rmse_mean"].round(0),
            "MAE": supporting["mae_mean"].round(0),
        })
        st.dataframe(supporting_table, hide_index=True, width="stretch")
        st.write(
            "These were tested with linear regression on the basic features. None of them helped. "
            "They look only at the inputs, and in this data the pattern that drives cost "
            "(smoking, and smoking with a high BMI) cannot be seen in the inputs alone."
        )

# ---------------------------------------------------------- Inside the model
with tab_inside:
    st.subheader("What the final model learned")
    st.write(
        "The final model is the average of two models. "
        "Both use the six inputs plus four extra features made from them."
    )

    features_table = pd.DataFrame({
        "Extra feature": ["age_squared", "bmi_30_or_more", "smoker_bmi", "smoker_bmi_30_or_more"],
        "How it is made": [
            "age × age",
            "1 if BMI is 30 or more, else 0",
            "BMI for smokers, 0 for non-smokers",
            "1 only for smokers with a BMI of 30 or more",
        ],
        "Why": [
            "Lets charges rise faster at older ages",
            "The effect of BMI is a jump at 30, not a steady slope",
            "BMI matters mainly for smokers",
            "Marks the highest-cost group",
        ],
    })
    st.dataframe(features_table, hide_index=True, width="stretch")

    # The Lasso member is a pipeline: preprocessing, then the model
    lasso_pipeline = model.named_estimators_["lasso"]
    feature_names = list(lasso_pipeline.named_steps["preprocess"].transform(person).columns)
    lasso_coefficients = pd.Series(lasso_pipeline.named_steps["model"].coef_, index=feature_names).sort_values()

    # The XGBoost member is wrapped for the log target, so its pipeline is one level in
    xgboost_pipeline = model.named_estimators_["xgboost"].regressor_
    xgboost_names = list(xgboost_pipeline.named_steps["preprocess"].transform(person).columns)
    xgboost_importance = pd.Series(
        xgboost_pipeline.named_steps["model"].feature_importances_, index=xgboost_names
    ).sort_values()

    left, right = st.columns(2)

    with left:
        st.markdown("#### Lasso: coefficients")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(lasso_coefficients.index, lasso_coefficients.values, color=COLOR_MAIN)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("change in the estimate, in dollars")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        zero_features = list(lasso_coefficients[lasso_coefficients == 0].index)
        st.write(
            "A coefficient says how much the estimate changes when its feature goes up by one unit. "
            "For the numeric features, one unit is one standard deviation."
        )
        st.markdown(
            "Lasso set {} coefficients to exactly zero: {}. This does not mean they are unimportant. "
            "Their information is already carried by the extra features.".format(
                len(zero_features), ", ".join(zero_features)
            )
        )

    with right:
        st.markdown("#### XGBoost: feature importance")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(xgboost_importance.index, xgboost_importance.values, color=COLOR_FINAL)
        ax.set_xlabel("importance (adds up to 1)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        top_feature = xgboost_importance.index[-1]
        st.markdown(
            "Importance says how much each feature helped the trees reduce their error. "
            "The most important feature is `{}` with {:.0%} of the total.".format(
                top_feature, xgboost_importance.iloc[-1]
            )
        )
        st.write(
            "A feature with an importance of zero was never needed, "
            "because the trees could get the same information from another feature."
        )

    st.markdown("#### Settings of the two models")
    st.json(info["members"])

# ----------------------------------------------------------------- Residuals
with tab_residuals:
    st.subheader("How the final model did on the test set")
    st.write(
        "A residual is the real charge minus the estimated charge. "
        "A positive residual means the model estimated too low. "
        "The test set is the 20% of the data the model never saw during training."
    )

    if not TEST_DATA_PATH.exists():
        st.info(
            "The file data/test.csv was not found, so the plots cannot be drawn. "
            "The data folder is not stored in the repository. "
            "Run notebooks/02_eda.ipynb to create it. The rest of the app works without it."
        )
    else:
        test_data = pd.read_csv(TEST_DATA_PATH)
        X_test = test_data.drop(columns="charges")
        y_test = test_data["charges"]

        test_predictions = model.predict(X_test)
        test_residuals = y_test - test_predictions

        one, two, three, four = st.columns(4)
        one.metric("R²", round(r2_score(y_test, test_predictions), 3))
        two.metric("RMSE", dollars(root_mean_squared_error(y_test, test_predictions)))
        three.metric("MAE", dollars(mean_absolute_error(y_test, test_predictions)))
        four.metric("Within $2,000", "{:.1%}".format((test_residuals.abs() <= 2000).mean()))

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

        for group, color in [("no", COLOR_NON_SMOKER), ("yes", COLOR_SMOKER)]:
            in_group = X_test["smoker"] == group
            if group == "yes":
                label = "smoker"
            else:
                label = "non-smoker"
            axes[0].scatter(test_predictions[in_group], y_test[in_group], color=color, alpha=0.6, label=label)
            axes[1].scatter(test_predictions[in_group], test_residuals[in_group], color=color, alpha=0.6, label=label)

        axes[0].plot([0, y_test.max()], [0, y_test.max()], color="black", linestyle="--")
        axes[0].set_xlabel("estimated charges")
        axes[0].set_ylabel("real charges")
        axes[0].set_title("Estimated against real")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].axhline(0, color="black", linestyle="--")
        axes[1].set_xlabel("estimated charges")
        axes[1].set_ylabel("residual (real minus estimated)")
        axes[1].set_title("Residuals")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        far_too_low = int((test_residuals > 10000).sum())

        st.markdown("#### What the plots show")
        st.markdown(
            "- Most points lie close to the dashed line, so most estimates are close to the real charge."
        )
        st.markdown(
            "- A few points sit far above the line. For {} of the {} test people the model was more than "
            "\\$10,000 too low. Nothing in their six inputs explains their high charges.".format(
                far_too_low, len(y_test)
            )
        )
        st.markdown(
            "- In cross-validation on the training data the scores were lower: R² {:.3f} and RMSE {}. "
            "The test set happened to contain fewer of the hard-to-predict people, so it flatters "
            "the model a little. Real performance is likely between the two.".format(
                cv_scores["r2"], dollars_text(cv_scores["rmse"])
            )
        )

# ----------------------------------------------------- About and limitations
with tab_about:
    st.subheader("About this project")

    st.markdown("#### The problem")
    st.write(
        "Medical insurance charges differ a lot from person to person. "
        "This project builds a model that estimates a person's yearly charges from six facts about them: "
        "age, sex, BMI, number of children, smoking status and region. "
        "It is problem 4.8 of the AIT511 Machine Learning course project."
    )

    st.markdown("#### The data")
    st.markdown(
        "We used the Medical Cost Personal Dataset from Kaggle: 1,338 people, six input features "
        "and the target, charges. One duplicated row was removed. The rest was split into "
        "{:,} training rows and {} test rows.".format(info["training_rows"], info["test_rows"])
    )

    st.markdown("#### How the model was built")
    st.markdown(
        "1. **Data analysis.** We found that smoking is by far the strongest factor, "
        "and that a high BMI raises charges sharply for smokers but hardly at all for non-smokers.\n"
        "2. **Features.** We turned that finding into four extra features.\n"
        "3. **Models.** We tried ten regression models, plus PCA, clustering and three ensembles, "
        "all scored with the same 5-fold cross-validation.\n"
        "4. **Choice.** We chose the average of Lasso and XGBoost from the cross-validation results.\n"
        "5. **Test.** Only then did we score it once on the test set."
    )

    st.markdown("#### Intended use")
    st.write(
        "This app is a teaching tool. It shows how a regression model turns personal attributes "
        "into a cost estimate, and how smoking, BMI and age work together. "
        "It is meant for learning about machine learning."
    )

    st.markdown("#### Limitations")
    st.markdown(
        "- **Not a quotation.** Real insurers use many more facts, their own pricing rules and legal limits.\n"
        "- **Adults aged 18 to 64 only.** The data has no children and no one over 64.\n"
        "- **United States data from a textbook.** The dataset comes from the book "
        "*Machine Learning with R*. It is not a real insurer's records, and its year is not documented. "
        "The dollar amounts do not reflect today's prices or any other country.\n"
        "- **Only six inputs.** Medical history, income and the type of insurance plan are missing. "
        "Because of this, some people's high charges cannot be predicted at all.\n"
        "- **Small dataset.** With 1,338 people, the accuracy figures themselves are uncertain.\n"
        "- **The estimate is an average for similar people,** not a prediction of what one person will be charged."
    )

    st.markdown("#### Ethical considerations")
    st.markdown(
        "- The model uses sex and region as inputs. In many places it is illegal to price insurance on such attributes. "
        "A real system would need a review for fairness before use.\n"
        "- A model like this could be used to deny cover to people with high predicted costs. "
        "It should inform understanding, not decide access to healthcare."
    )

    st.markdown("#### Final model details")
    st.markdown("**Model:** " + info["model_name"])
    st.markdown("**Technique:** " + info["technique"])
    st.markdown("Library versions used to train it:")
    st.json(info["library_versions"])

    st.warning(DISCLAIMER)
