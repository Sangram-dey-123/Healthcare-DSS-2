
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Healthcare DSS",
    page_icon="🏥",
    layout="wide"
)

# ==========================================================
# LOAD MODEL
# ==========================================================

model = joblib.load("healthcare_xgboost_model.pkl")

# ==========================================================
# TITLE
# ==========================================================

st.title("🏥 Healthcare Decision Support System")

st.markdown(
    """
    ### ML-Based Healthcare Risk Prediction and Decision Support

    This system uses a machine-learning model to estimate
    patient risk and provide an academic decision-support
    recommendation.
    """
)

st.divider()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Healthcare DSS")

st.sidebar.info(
    """
    **Framework Components**

    • Patient Data  
    • Feature Selection  
    • Machine Learning  
    • Risk Prediction  
    • Explainability  
    • Decision Support
    """
)

# ==========================================================
# PATIENT INPUT
# ==========================================================

st.header("👤 Patient Information")

col1, col2 = st.columns(2)

with col1:

    glucose = st.number_input(
        "Glucose",
        min_value=0.0,
        max_value=500.0,
        value=120.0
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=40
    )

    hypertension = st.selectbox(
        "Hypertension",
        [0, 1],
        format_func=lambda x:
        "No" if x == 0 else "Yes"
    )

    diabetes = st.selectbox(
        "Diabetes",
        [0, 1],
        format_func=lambda x:
        "No" if x == 0 else "Yes"
    )

with col2:

    smoking = st.selectbox(
        "Smoking",
        [0, 1],
        format_func=lambda x:
        "No" if x == 0 else "Yes"
    )

    cholesterol = st.number_input(
        "Cholesterol",
        min_value=0.0,
        max_value=500.0,
        value=180.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0.0,
        max_value=300.0,
        value=120.0
    )

# ==========================================================
# PREDICTION
# ==========================================================

if st.button(
    "🔍 Predict Patient Risk",
    use_container_width=True
):

    patient = pd.DataFrame({

        "Glucose": [glucose],

        "Age": [age],

        "Hypertension": [hypertension],

        "Diabetes": [diabetes],

        "Smoking": [smoking],

        "Cholesterol": [cholesterol],

        "Blood_Pressure": [blood_pressure]
    })

    # ------------------------------------------------------
    # MODEL PREDICTION
    # ------------------------------------------------------

    prediction = model.predict(patient)[0]

    probability = model.predict_proba(
        patient
    )[0, 1]

    probability_percent = probability * 100

    # ------------------------------------------------------
    # RISK CLASSIFICATION
    # ------------------------------------------------------

    if probability < 0.30:

        risk_level = "Low Risk"

        recommendation = (
            "Routine monitoring and healthy lifestyle "
            "management are suggested."
        )

    elif probability < 0.70:

        risk_level = "Moderate Risk"

        recommendation = (
            "Closer monitoring and further assessment "
            "are suggested."
        )

    else:

        risk_level = "High Risk"

        recommendation = (
            "Clinical review and further assessment "
            "are suggested."
        )

    # ======================================================
    # RESULTS
    # ======================================================

    st.divider()

    st.header("📊 Prediction Results")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Risk Probability",
            f"{probability_percent:.2f}%"
        )

    with c2:

        st.metric(
            "Predicted Class",
            "High Risk"
            if prediction == 1
            else "Low Risk"
        )

    with c3:

        st.metric(
            "Risk Level",
            risk_level
        )

    # ======================================================
    # DSS RECOMMENDATION
    # ======================================================

    st.subheader("💡 DSS Recommendation")

    if risk_level == "Low Risk":

        st.success(recommendation)

    elif risk_level == "Moderate Risk":

        st.warning(recommendation)

    else:

        st.error(recommendation)

    # ======================================================
    # PATIENT DATA
    # ======================================================

    st.subheader("Patient Data")

    st.dataframe(
        patient,
        use_container_width=True
    )

    # ======================================================
    # PROBABILITY GRAPH
    # ======================================================

    st.subheader("Risk Probability")

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    ax.bar(
        ["Risk Probability"],
        [probability_percent]
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Probability (%)")

    ax.set_title(
        "Predicted Healthcare Risk Probability"
    )

    st.pyplot(fig)

    # ======================================================
    # FEATURE IMPORTANCE
    # ======================================================

    if hasattr(model, "feature_importances_"):

        st.subheader(
            "🔍 XGBoost Feature Importance"
        )

        feature_names = [
            "Glucose",
            "Age",
            "Hypertension",
            "Diabetes",
            "Smoking",
            "Cholesterol",
            "Blood_Pressure"
        ]

        importance_df = pd.DataFrame({

            "Feature": feature_names,

            "Importance":
                model.feature_importances_
        })

        importance_df = (
            importance_df
            .sort_values(
                "Importance",
                ascending=False
            )
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        fig2, ax2 = plt.subplots(
            figsize=(9, 5)
        )

        ax2.barh(
            importance_df["Feature"],
            importance_df["Importance"]
        )

        ax2.set_xlabel(
            "Importance"
        )

        ax2.set_ylabel(
            "Feature"
        )

        ax2.set_title(
            "XGBoost Feature Importance"
        )

        ax2.invert_yaxis()

        st.pyplot(fig2)

    # ======================================================
    # DISCLAIMER
    # ======================================================

    st.divider()

    st.caption(
        "Academic decision-support prototype only. "
        "The prediction is not a medical diagnosis."
    )
