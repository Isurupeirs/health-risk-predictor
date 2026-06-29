import streamlit as st
import numpy as np
import joblib
import json

st.set_page_config(
    page_title="Health Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def load_model():
    model  = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    with open('feature_names.json') as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, feature_names = load_model()

st.title("🩺 Health Risk Predictor")
st.markdown(
    "Enter your lifestyle and health details below. "
    "The model will estimate your diabetes risk based on "
    "patterns learned from clinical data."
)
st.divider()

st.subheader("Your details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Number of pregnancies", min_value=0, max_value=20, value=1,
        help="Enter 0 if not applicable"
    )
    glucose = st.slider(
        "Glucose level (mg/dL)", min_value=50, max_value=250, value=110,
        help="Fasting blood glucose. Normal: 70–99 mg/dL"
    )
    blood_pressure = st.slider(
        "Blood pressure (mmHg)", min_value=40, max_value=140, value=72,
        help="Diastolic blood pressure"
    )
    skin_thickness = st.slider(
        "Skin thickness (mm)", min_value=5, max_value=80, value=23,
        help="Tricep skin fold thickness"
    )

with col2:
    insulin = st.slider(
        "Insulin level (μU/mL)", min_value=0, max_value=600, value=80,
        help="2-hour serum insulin. Normal fasting: 2–25 μU/mL"
    )
    bmi = st.slider(
        "BMI", min_value=15.0, max_value=55.0, value=28.0, step=0.1,
        help="Body Mass Index. Healthy: 18.5–24.9"
    )
    diabetes_pedigree = st.slider(
        "Diabetes pedigree score", min_value=0.05, max_value=2.5,
        value=0.35, step=0.01,
        help="Family history score. Higher = stronger family history"
    )
    age = st.slider(
        "Age", min_value=18, max_value=90, value=30
    )

st.divider()

if st.button("Predict my risk", type="primary", use_container_width=True):

    input_data = np.array([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, diabetes_pedigree, age
    ]])

    input_scaled = scaler.transform(input_data)
    prob = model.predict_proba(input_scaled)[0][1]
    risk_pct = round(prob * 100, 1)

    st.subheader("Your result")

    if prob < 0.35:
        st.success(f"✅ Low risk — {risk_pct}% estimated diabetes risk")
        risk_label = "low"
    elif prob < 0.65:
        st.warning(f"⚠️ Moderate risk — {risk_pct}% estimated diabetes risk")
        risk_label = "moderate"
    else:
        st.error(f"🔴 High risk — {risk_pct}% estimated diabetes risk")
        risk_label = "high"

    st.progress(float(prob))  # cast to Python float — fixes float32 error

    st.subheader("What this means")
    st.markdown(
        f"The model estimates a **{risk_pct}%** probability of diabetes "
        f"based on your inputs. This is a screening tool only — "
        f"it does not replace a medical diagnosis."
    )

    st.subheader("Personalised recommendations")

    recs = []
    if glucose > 125:
        recs.append("Your glucose level is elevated. Consider reducing "
                    "sugar and refined carbohydrate intake.")
    if bmi > 27.5:
        recs.append(f"Your BMI of {bmi} is above the healthy range. "
                    "Even a 5–10% weight reduction significantly lowers "
                    "diabetes risk.")
    if blood_pressure > 90:
        recs.append("Your blood pressure is high. Reducing salt intake, "
                    "exercising regularly, and managing stress can help.")
    if insulin > 200:
        recs.append("Your insulin level is elevated, which can indicate "
                    "insulin resistance. A low-glycaemic diet may help.")
    if age > 45 and risk_label != "low":
        recs.append("Age is a non-modifiable risk factor. Annual blood "
                    "glucose screening is recommended from age 45.")
    if diabetes_pedigree > 0.8:
        recs.append("Your family history score is high. Preventive "
                    "lifestyle changes are especially important for you.")

    if not recs:
        recs.append("Your inputs are within healthy ranges. Maintain "
                    "your current lifestyle — regular exercise, balanced "
                    "diet, and annual health checks.")

    for rec in recs:
        st.markdown(f"- {rec}")

    st.divider()
    st.caption(
        "Model: XGBoost trained on PIMA Indians Diabetes Dataset. "
        "For educational purposes only. Always consult a healthcare professional."
    )