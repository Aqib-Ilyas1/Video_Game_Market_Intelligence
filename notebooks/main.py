import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import joblib
import os


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Video Game Market Intelligence",
    page_icon="🎮",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    font-size: 40px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 18px;
    color: #666666;
    margin-bottom: 30px;
}

.metric-card {
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #dddddd;
}

.warning-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #fff3cd;
    border: 1px solid #ffeeba;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🎮 Video Game Market Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Classification using Logistic Regression'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Project Settings")

    st.write("### Model")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Scaler:** StandardScaler")
    st.write("**Test Size:** 20%")
    st.write("**Random State:** 42")

    st.divider()

    st.write("### Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )


# ============================================================
# LOAD DATA
# ============================================================

if uploaded_file is None:

    st.info(
        "👈 Please upload your `.csv` file from the sidebar."
    )

    st.markdown("""
    ### About this project

    This application uses a Logistic Regression machine learning
    model to classify video game market intelligence as:

    - ****
    - ****


    ### Workflow

    **Dataset → Cleaning → Encoding → Train/Test Split → Scaling → Logistic Regression → Evaluation → Prediction**
    """)

    st.stop()


# ============================================================
# READ DATA
# ============================================================

try:

    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error(f"Error reading CSV file: {e}")

    st.stop()


# ============================================================
# DATA PREPROCESSING
# ============================================================

required_columns = ["diagnosis"]

if "diagnosis" not in df.columns:

    st.error(
        "The uploaded dataset must contain a `diagnosis` column."
    )

    st.stop()


# Remove unnecessary columns

columns_to_drop = []

if "id" in df.columns:
    columns_to_drop.append("id")

if "Unnamed: 32" in df.columns:
    columns_to_drop.append("Unnamed: 32")

df = df.drop(columns=columns_to_drop)


# Encode diagnosis

df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})


# Remove rows where diagnosis could not be mapped

df = df.dropna(subset=["diagnosis"])


# ============================================================
# FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["diagnosis"])

y = df["diagnosis"]


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# ============================================================
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ============================================================
# MODEL TRAINING
# ============================================================

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_scaled,
    y_train
)


# ============================================================
# MODEL PREDICTIONS
# ============================================================

y_pred = model.predict(
    X_test_scaled
)

y_probability = model.predict_proba(
    X_test_scaled
)[:, 1]


# ============================================================
# MODEL METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset",
    "📈 Model Performance",
    "🔮 Prediction",
    "ℹ️ About Project"
])


# ============================================================
# TAB 1 — DATASET
# ============================================================

with tab1:

    st.header("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Rows",
            df.shape[0]
        )

    with col2:
        st.metric(
            "Features",
            X.shape[1]
        )

    with col3:
        st.metric(
            "Benign",
            int((y == 0).sum())
        )

    with col4:
        st.metric(
            "Malignant",
            int((y == 1).sum())
        )


    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


    st.subheader("Dataset Shape")

    st.write(
        f"Rows: **{df.shape[0]}**  \n"
        f"Columns: **{df.shape[1]}**"
    )


    st.subheader("Diagnosis Distribution")

    diagnosis_counts = df["diagnosis"].map({
        0: "Benign",
        1: "Malignant"
    }).value_counts()

    st.bar_chart(
        diagnosis_counts
    )


# ============================================================
# TAB 2 — MODEL PERFORMANCE
# ============================================================

with tab2:

    st.header("📈 Model Performance")

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Accuracy",
            f"{accuracy:.3f}"
        )

    with col2:
        st.metric(
            "Precision",
            f"{precision:.3f}"
        )

    with col3:
        st.metric(
            "Recall",
            f"{recall:.3f}"
        )

    with col4:
        st.metric(
            "F1 Score",
            f"{f1:.3f}"
        )

    with col5:
        st.metric(
            "ROC-AUC",
            f"{roc_auc:.3f}"
        )


    st.divider()


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    st.subheader("Confusion Matrix")

    cm_df = pd.DataFrame(
        cm,

        index=[
            "Actual Benign",
            "Actual Malignant"
        ],

        columns=[
            "Predicted Benign",
            "Predicted Malignant"
        ]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,

        target_names=[
            "Benign",
            "Malignant"
        ],

        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )


# ============================================================
# TAB 3 — PREDICTION
# ============================================================

with tab3:

    st.header("🔮 Predict a New Patient")

    st.warning(
        "⚠️ This application is for educational and demonstration "
        "purposes only. A machine-learning prediction is NOT a "
        "confirmed medical diagnosis."
    )


    st.write(
        "Enter the patient's 30 numerical feature values below."
    )


    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    # We use the median of each feature as the initial value.
    # The user can change these values.

    default_values = {}

    for feature in X.columns:

        default_values[feature] = float(
            X[feature].median()
        )


    # ========================================================
    # INPUT FORM
    # ========================================================

    with st.form("prediction_form"):

        st.subheader("Patient Measurements")

        col1, col2, col3 = st.columns(3)

        input_values = {}


        # Divide features into 3 columns

        feature_groups = [
            X.columns[0:10],
            X.columns[10:20],
            X.columns[20:30]
        ]


        # ----------------------------------------------------
        # COLUMN 1
        # ----------------------------------------------------

        with col1:

            for feature in feature_groups[0]:

                input_values[feature] = st.number_input(
                    feature,

                    value=default_values[feature],

                    format="%.6f"
                )


        # ----------------------------------------------------
        # COLUMN 2
        # ----------------------------------------------------

        with col2:

            for feature in feature_groups[1]:

                input_values[feature] = st.number_input(
                    feature,

                    value=default_values[feature],

                    format="%.6f"
                )


        # ----------------------------------------------------
        # COLUMN 3
        # ----------------------------------------------------

        with col3:

            for feature in feature_groups[2]:

                input_values[feature] = st.number_input(
                    feature,

                    value=default_values[feature],

                    format="%.6f"
                )


        predict_button = st.form_submit_button(
            "🔍 Predict",
            use_container_width=True
        )


    # ========================================================
    # PREDICTION
    # ========================================================

    if predict_button:

        new_patient = pd.DataFrame(
            [input_values],

            columns=X.columns
        )


        # Scale patient data

        new_patient_scaled = scaler.transform(
            new_patient
        )


        # Prediction

        prediction = model.predict(
            new_patient_scaled
        )


        # Probability

        probabilities = model.predict_proba(
            new_patient_scaled
        )[0]


        malignant_probability = probabilities[1]

        benign_probability = probabilities[0]


        st.divider()

        st.subheader("Prediction Result")


        if prediction[0] == 1:

            st.error(
                "🔴 Model Prediction: MALIGNANT"
            )

        else:

            st.success(
                "🟢 Model Prediction: BENIGN"
            )


        # ----------------------------------------------------
        # PROBABILITIES
        # ----------------------------------------------------

        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Benign Probability",
                f"{benign_probability:.2%}"
            )


        with col2:

            st.metric(
                "Malignant Probability",
                f"{malignant_probability:.2%}"
            )


        # ====================================================
        # GEMINI PRECAUTIONS
        # ====================================================

        if prediction[0] == 1:

            st.divider()

            st.subheader(
                "⚠️ Physical Precautions"
            )

            st.info(
                "The following section provides general "
                "patient-friendly precautions. It does not "
                "provide cancer treatment or medical diagnosis."
            )


            # Check API key

            try:

                from config import GEMINI_API_KEY

                from google import genai

                client = genai.Client(
                    api_key=GEMINI_API_KEY
                )


                prompt = """
                A machine learning breast cancer classification
                model has predicted a patient's tumor as Malignant.

                Provide practical PHYSICAL PRECAUTIONS that the
                person can follow while waiting for professional
                medical evaluation.

                Focus on:

                - Avoiding excessive physical exertion
                - Getting adequate rest and sleep
                - Maintaining a balanced and nutritious diet
                - Staying adequately hydrated
                - Avoiding smoking and tobacco
                - Avoiding excessive alcohol consumption
                - Avoiding unnecessary medicines or supplements
                  without medical advice
                - Following the doctor's instructions and attending
                  medical follow-up

                Give 6 to 8 short, practical precautions.

                IMPORTANT:

                - Do not prescribe medicines.
                - Do not recommend specific cancer treatments.
                - Do not claim these precautions cure cancer.
                - The ML prediction is NOT a confirmed cancer diagnosis.
                - Recommend further evaluation by a qualified
                  healthcare professional.
                - Keep the response simple and patient-friendly.
                """


                with st.spinner(
                    "Generating precautions..."
                ):

                    response = client.models.generate_content(

                        model="gemini-3.6-flash",

                        contents=prompt
                    )


                st.markdown(
                    response.text
                )


            except ImportError:

                st.warning(
                    "Gemini package is not installed. "
                    "Install it using: pip install google-genai"
                )


            except Exception as e:

                st.error(
                    f"Gemini could not generate the response: {e}"
                )


# ============================================================
# TAB 4 — ABOUT
# ============================================================

with tab4:

    st.header("ℹ️ About This Project")

    st.write("""
    ### Breast Cancer Classification using Machine Learning

    This project uses **Logistic Regression** to classify breast
    tumors into two categories:

    - Benign
    - Malignant

    ### Machine Learning Pipeline

    1. Load the dataset
    2. Check missing values
    3. Remove unnecessary columns
    4. Encode diagnosis
    5. Separate features and target
    6. Split data into training and testing sets
    7. Standardize numerical features
    8. Train Logistic Regression
    9. Evaluate the model
    10. Predict new patient measurements

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Joblib
    - Google Gemini API
    """)

    st.divider()

    st.warning("""
    **Medical Disclaimer**

    This project is an educational machine-learning application.
    Its predictions should not be treated as a medical diagnosis.
    Any medical concern or abnormal result should be evaluated by
    a qualified healthcare professional.
    """)