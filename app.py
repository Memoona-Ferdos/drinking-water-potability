# ==========================================================
# DRINKING WATER POTABILITY ASSESSMENT AND SAFETY PREDICTOR
# Main Streamlit Application
# ==========================================================
# RUN THIS FILE WITH:   streamlit run app/app.py
# (Do NOT run it with "python app.py" or the VS Code Run button.)
# ==========================================================

import sys

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================================
# 0. LAUNCH GUARD & AUTO-BOOTSTRAPPER
# ==========================================================
# If this file is started as a normal Python script (e.g. from
# VS Code's Run button or `python app/app.py`), automatically
# bootstrap the Streamlit server using Python. This avoids
# "missing ScriptRunContext" warnings and bypasses Windows
# Application Control blocking on streamlit.exe.


def running_inside_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return True  # If detection fails, do not block the app.


if not running_inside_streamlit():
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(stcli.main())


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================
# Walk upward from this file until the folder containing
# models/best_model.pkl is found. Works at any nesting depth.


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl" if (BASE_DIR / "best_model.pkl").exists() else BASE_DIR / "models" / "best_model.pkl"
DATA_PATH = BASE_DIR / "water_potability.csv" if (BASE_DIR / "water_potability.csv").exists() else BASE_DIR / "data" / "water_potability.csv"

# Automatically finds best_model.pkl whether in root or models/
MODEL_PATH = BASE_DIR / "best_model.pkl" if (BASE_DIR / "best_model.pkl").exists() else BASE_DIR / "models" / "best_model.pkl"
DATA_PATH = BASE_DIR / "water_potability.csv" if (BASE_DIR / "water_potability.csv").exists() else BASE_DIR / "data" / "water_potability.csv"


import os
import joblib

# Points directly to /mount/src/drinking-water-potability
# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "best_model.pkl"
    if (BASE_DIR / "best_model.pkl").exists()
    else BASE_DIR / "models" / "best_model.pkl"
)

DATA_PATH = (
    BASE_DIR / "water_potability.csv"
    if (BASE_DIR / "water_potability.csv").exists()
    else BASE_DIR / "data" / "water_potability.csv"
)

COMPARISON_PATH = (
    BASE_DIR / "model_comparison.csv"
    if (BASE_DIR / "model_comparison.csv").exists()
    else BASE_DIR / "reports" / "model_comparison.csv"
)

FIGURE_PATH = (
    BASE_DIR / "reports" / "figures"
    if (BASE_DIR / "reports" / "figures").exists()
    else BASE_DIR / "reports"
)


# ==========================================================
# 2. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Water Potability Predictor",
    page_icon="💧",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# 3. CUSTOM CSS (DARK THEME & MOBILE OPTIMIZED)
# ==========================================================

st.markdown("""
<style>

/* Deep slate-navy background across main screen and header */
.stApp, .main, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #0b1320 !important;
    color: #f1f5f9 !important;
}

/* Slightly elevated dark surface for sidebar navigation */
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background-color: #111c2e !important;
    color: #f1f5f9 !important;
    border-right: 1px solid #1e293b;
}

/* Crisp light text across all paragraphs, labels, lists, and radio buttons */
.stApp p, .stApp span, .stApp label, .stApp li,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stMarkdownContainer"] p {
    color: #e2e8f0 !important;
}

/* Bright sky-blue headings for strong hierarchy on dark backgrounds */
h1 {
    color: #38bdf8 !important;
}

h2, h3 {
    color: #7dd3fc !important;
}

/* Dark metric cards with subtle cyan border */
div[data-testid="stMetric"] {
    background-color: #152238 !important;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #1e3a5f;
}

div[data-testid="stMetric"] label {
    color: #94a3b8 !important;
}

div[data-testid="stMetric"] div {
    color: #f8fafc !important;
}

/* Dark styling for number inputs and selectboxes */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #152238 !important;
    color: #f8fafc !important;
    border-color: #334155 !important;
}

input {
    color: #f8fafc !important;
}

/* Primary action buttons */
button[kind="primary"], div.stFormSubmitButton > button {
    background-color: #0284c7 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3b. STREAMLIT VERSION COMPATIBILITY HELPERS
# ==========================================================
# Newer Streamlit versions replace use_container_width=True with
# width="stretch". These helpers try the new form first and fall
# back to the old one, so the app runs on either version.


def show_dataframe(data):
    try:
        st.dataframe(data, width="stretch")
    except TypeError:
        st.dataframe(data, use_container_width=True)


def show_image(path):
    try:
        st.image(str(path), width="stretch")
    except TypeError:
        st.image(str(path), use_container_width=True)


def stretch_button(label):
    try:
        return st.form_submit_button(label, width="stretch")
    except TypeError:
        return st.form_submit_button(label, use_container_width=True)


# ==========================================================
# 4. LOAD DATASET AND TRAINED MODEL
# ==========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    data.columns = data.columns.str.strip()

    return data


try:

    model = load_model()

    df = load_dataset()

except Exception as error:

    st.error(f"Application loading error: {error}")

    st.stop()


# ==========================================================
# 5. FEATURE CONFIGURATION
# ==========================================================

features = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

# Confirm that the model uses the expected features. Some saved
# models do not store feature names, so check safely first.
model_features = getattr(model, "feature_names_in_", None)

if model_features is not None and list(model_features) != features:

    st.error(
        "Feature order mismatch. "
        "Check the feature columns used during model training.\n\n"
        f"Model expects: {list(model_features)}"
    )

    st.stop()

if not all(feature in df.columns for feature in features):

    st.error("One or more expected dataset columns are missing.")

    st.stop()

if "Potability" not in df.columns:

    st.error("Target column Potability is missing.")

    st.stop()


feature_labels = {

    "ph": "pH Level",

    "Hardness": "Hardness",

    "Solids": "Total Dissolved Solids",

    "Chloramines": "Chloramines",

    "Sulfate": "Sulfate",

    "Conductivity": "Conductivity",

    "Organic_carbon": "Organic Carbon",

    "Trihalomethanes": "Trihalomethanes",

    "Turbidity": "Turbidity"
}


feature_units = {

    "ph": "",

    "Hardness": "mg/L",

    "Solids": "ppm",

    "Chloramines": "mg/L",

    "Sulfate": "mg/L",

    "Conductivity": "μS/cm",

    "Organic_carbon": "mg/L",

    "Trihalomethanes": "μg/L",

    "Turbidity": "NTU"
}


# ==========================================================
# 6. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("💧 Water Predictor")

st.sidebar.caption(
    "Municipal Water Quality & Safety Screening"
)

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Water Potability Predictor",
        "Exploratory Data Analysis",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "🏛️ **Municipal Water Testing System**\n\n"
    "- **Domain:** Municipal Filtration & Safety Certification\n"
    "- **AI Techniques:** EDA + Decision Tree / Random Forest\n"
    "- **Deployment:** Cloud Web & Android App"
)


# ==========================================================
# 7. HOME PAGE
# ==========================================================

if page == "Home":

    st.title("💧 Drinking Water Potability Assessment and Safety Predictor")

    st.subheader(
        "AI-Driven Screening for Municipal Water Filtration & Safety Certification Testing"
    )

    st.write(
        """
        Welcome to the **Drinking Water Potability Assessment and Safety Predictor**.

        Designed for **municipal water filtration plants and safety certification workflows**,
        this system applies **Exploratory Data Analysis (EDA)** and **Decision Tree / Random Forest**
        classification to screen physicochemical water-quality measurements prior to formal
        regulatory certification and distribution.
        """
    )

    st.divider()

    total_samples = len(df)
    total_features = len(features)
    missing_values = int(df[features].isnull().sum().sum())
    potable_samples = int((df["Potability"] == 1).sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", total_samples)
    col2.metric("Input Features", total_features)
    col3.metric("Potable Class Samples", potable_samples)
    col4.metric("Missing Measurements", missing_values)

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
- Perform **Exploratory Data Analysis (EDA)** on municipal water-quality parameters.
- Handle missing sensor and lab measurements using **median imputation**.
- Train and compare **Decision Tree** and **Random Forest** classifiers.
- Provide rapid **pre-certification potability screening** for post-filtration water batches.
- Deliver accessible cross-platform testing via web and Android mobile interfaces.
    """)

    st.subheader("Machine Learning Workflow")

    st.info(
        "Water Quality Dataset → Median Imputation → Train/Test Split → "
        "Decision Tree & Random Forest → Model Evaluation → Safety Screening"
    )

    st.subheader("Monitored Physicochemical Parameters")

    st.write(", ".join(feature_labels.values()))

    st.warning(
        "This is a machine-learning pre-screening tool for municipal water quality assessment. "
        "It supports preliminary filtration checks but does not replace mandatory microbiological "
        "and regulatory laboratory certification tests."
    )


# ==========================================================
# 8. WATER POTABILITY PREDICTOR
# ==========================================================

elif page == "Water Potability Predictor":

    st.title("💧 Water Potability Prediction")

    st.write(
        "Enter the nine water-quality measurements below."
    )

    st.info(
        "Enter measurements in the units shown. "
        "The default values are dataset medians for convenience."
    )

    # Use training-dataset medians as convenient defaults.
    medians = df[features].median()

    with st.form("water_prediction_form"):

        st.subheader("Enter Water Quality Measurements")

        col1, col2, col3 = st.columns(3)

        user_values = {}

        columns = [col1, col2, col3]

        for index, feature in enumerate(features):

            current_column = columns[index % 3]

            with current_column:

                label = feature_labels[feature]

                unit = feature_units[feature]

                if unit:
                    label = f"{label} ({unit})"

                user_values[feature] = st.number_input(

                    label,

                    value=float(medians[feature]),

                    format="%.4f",

                    key=f"input_{feature}"

                )

        submitted = stretch_button("🔍 Predict Potability")

    if submitted:

        # Maintain exactly the same feature order as training.
        input_data = pd.DataFrame(
            [[user_values[feature] for feature in features]],
            columns=features
        )

        # Use the saved preprocessing + classifier pipeline.
        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        st.divider()

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:

                st.success(
                    "Predicted dataset class: POTABLE (1)"
                )

            else:

                st.error(
                    "Predicted dataset class: NON-POTABLE (0)"
                )

        with result_col2:

            st.metric(
                "Predicted Class",
                prediction
            )

        st.subheader("Model-Estimated Class Scores")

        probability_df = pd.DataFrame({

            "Class": [
                "Non-Potable (0)",
                "Potable (1)"
            ],

            "Estimated Score": probabilities

        })

        st.bar_chart(
            probability_df.set_index("Class")
        )

        st.caption(
            "These are the classifier's estimated class probabilities, "
            "not laboratory-confirmed safety probabilities."
        )

        st.subheader("Entered Water Measurements")

        show_dataframe(input_data)

        st.warning(
            "Do not use this prediction to decide whether water "
            "is safe to drink. A potable-class prediction is not "
            "a guarantee of safety. Obtain appropriate laboratory "
            "testing before making drinking-water decisions."
        )

# ==========================================================
# 9. EXPLORATORY DATA ANALYSIS
# ==========================================================

elif page == "Exploratory Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    st.write(
        "Explore the water-quality dataset through "
        "statistical summaries and visualizations."
    )

    st.subheader("Dataset Preview")

    show_dataframe(df.head(10))

    st.subheader("Statistical Summary")

    show_dataframe(df[features].describe())

    st.divider()

    # Target distribution
    st.subheader("Potability Class Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=df,
        x="Potability",
        hue="Potability",
        palette="Set2",
        legend=False,
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-Potable", "Potable"])

    ax.set_xlabel("Potability Class")
    ax.set_ylabel("Number of Samples")

    st.pyplot(fig)

    plt.close(fig)

    # Missing values
    st.subheader("Missing Value Analysis")

    missing = df[features].isnull().sum()

    missing = missing[missing > 0]

    if len(missing) > 0:

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.barplot(
            x=missing.index,
            y=missing.values,
            ax=ax
        )

        ax.set_title("Missing Values by Feature")

        ax.set_xlabel("Features")

        ax.set_ylabel("Missing Count")

        plt.xticks(rotation=25)

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.success("No missing feature values found.")

    # Feature distributions
    st.subheader("Feature Distribution")

    selected_feature = st.selectbox(
        "Select a feature",
        features
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        data=df,
        x=selected_feature,
        kde=True,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {selected_feature}"
    )

    st.pyplot(fig)

    plt.close(fig)

    # Correlation heatmap
    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Water Quality Feature Correlations")

    st.pyplot(fig)

    plt.close(fig)


# ==========================================================
# 10. MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    st.title("📈 Machine Learning Model Performance")

    st.write(
        "Compare the Decision Tree and Random Forest "
        "classifiers using the held-out test results."
    )

    if COMPARISON_PATH.exists():

        results = pd.read_csv(COMPARISON_PATH)

        if "Model" not in results.columns:

            st.error("Model column is missing from comparison CSV.")

            st.stop()

        st.subheader("Model Comparison Table")

        numeric_columns = results.select_dtypes(
            include="number"
        ).columns

        show_dataframe(
            results.style.format(
                {column: "{:.4f}" for column in numeric_columns}
            )
        )

        if "Macro F1" in results.columns:

            st.subheader("Macro F1 Comparison")

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.barplot(
                data=results,
                x="Model",
                y="Macro F1",
                hue="Model",
                legend=False,
                ax=ax
            )

            ax.set_ylim(0, 1)

            st.pyplot(fig)

            plt.close(fig)

    else:

        st.warning(
            "Model comparison CSV not found. "
            "Run the Session 3 notebook's save-results cell."
        )

    st.divider()

    st.subheader("Saved Evaluation Graphs")

    saved_figures = [

        (
            "Decision Tree Confusion Matrix",
            "08_decision_tree_confusion_matrix.png"
        ),

        (
            "Random Forest Confusion Matrix",
            "09_random_forest_confusion_matrix.png"
        ),

        (
            "ROC Curve Comparison",
            "10_roc_curve_comparison.png"
        ),

        (
            "Model Performance Comparison",
            "07_model_comparison.png"
        )

    ]

    for title, filename in saved_figures:

        image_path = FIGURE_PATH / filename

        if image_path.exists():

            st.write(f"**{title}**")

            show_image(image_path)

        else:

            st.info(
                f"{filename} is not available yet."
            )


# ==========================================================
# 11. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Drinking Water Potability Assessment and Safety Predictor | "
    "AI & Mobile Robotics Academic Project"
)
