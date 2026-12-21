
import streamlit as st
import pandas as pd
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="DiaPredict AI",
    page_icon="🩺",
    layout="centered"
)

# Load Trained Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "diapredict_model.joblib")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found!")
    st.write("Looking in:", BASE_DIR)
    st.write("Files available:", os.listdir(BASE_DIR))
    st.stop()

saved = joblib.load(MODEL_PATH)
model = saved["model"]


# Custom Styling
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #fff5f8, #f2f5ff);
}

.block-container {
    padding-top: 3rem;
    padding-bottom: 2rem;
    max-width: 750px;
}

h1 {
    color: #b34b78;
    text-align: center;
}

h2, h3 {
    color: #8e4267;
}

div[data-testid="stForm"] {
    background-color: rgba(255, 255, 255, 0.75);
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #f0dce8;
}

div.stButton > button {
    background-color: #b34b78;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.7rem 1.5rem;
    width: 100%;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #92385f;
    color: white;
}

div[data-testid="stNumberInput"] {
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)


# Main Heading
st.title("🩺 DiaPredict AI")

st.markdown(
    "<p style='text-align:center; color:#777;'>"
    "An AI-Based Diabetes Risk Screening Prototype"
    "</p>",
    unsafe_allow_html=True
)

st.write("")

st.write(
    "Enter sample health measurements below to demonstrate "
    "how a machine-learning model generates a prediction."
)

st.write("")

st.info(
    "Educational project only. This tool cannot diagnose diabetes "
    "or replace professional medical advice."
)


# Health Input Form
with st.form("health_form"):

    st.markdown("### 📝 Health Measurements")

    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0, max_value=20, value=1
    )

    glucose = st.number_input(
        "Glucose",
        min_value=0, max_value=300, value=120
    )

    bp = st.number_input(
        "Blood Pressure",
        min_value=0, max_value=200, value=70
    )

    skin = st.number_input(
        "Skin Thickness",
        min_value=0, max_value=100, value=20
    )

    insulin = st.number_input(
        "Insulin",
        min_value=0, max_value=1000, value=80
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0, max_value=100.0,
        value=25.0, step=0.1
    )

    pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0, max_value=3.0,
        value=0.5, step=0.01
    )

    age = st.number_input(
        "Age",
        min_value=1, max_value=120, value=30
    )

    st.write("")

    submitted = st.form_submit_button(
        "Check Model Prediction"
    )


# Prediction
if submitted:

    row = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age
    }])

    probability = model.predict_proba(row)[0][1]

    st.write("")

    st.markdown("### 📊 Model Result")

    st.metric(
        "Estimated Model Probability",
        f"{probability:.1%}"
    )

    st.caption(
        "This is a model-generated estimate from a public dataset, "
        "not a person's confirmed medical risk."
    )

    st.warning(
        "This result is not a diagnosis. Consult a qualified "
        "healthcare professional for medical assessment."
    )


# Footer
st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px 0;">

        <h4 style="color:#b34b78;">DiaPredict AI</h4>

        <p style="color:#777; font-size:14px;">
            A Student Project | Educational Demonstration
        </p>

        <p style="color:#8e4267; font-size:14px;">
            <b>Project Created By</b><br>
            Anshuman | Angel | Avika | Anushita
        </p>

    </div>
    """,
    unsafe_allow_html=True
)
