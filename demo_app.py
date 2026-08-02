
import streamlit as st
import joblib
from pipeline_logic import MetforminSafetyPipeline
import pandas as pd

# 1. Load the Logic and the Model
pipeline = MetforminSafetyPipeline()
model = joblib.load('metformin_risk_model.joblib')

st.title("💊 Metformin Safety AI Dashboard")
st.write("Cross-disciplinary risk assessment for nitrosamine contaminants.")

# 2. User Inputs
formulation = st.selectbox("Product Formulation", ["IR", "ER"])
dose = st.slider("Dose Strength (mg)", 500, 2000, 500)

if st.button("Run Safety Check"):
    # Use the pipeline logic to prepare the data
    input_df = pd.DataFrame([{'formulation': formulation, 'dose_mg': dose}])
    _, X = pipeline.engineer_features(input_df)
    
    # Use the model to predict
    prob = model.predict_proba(X)[0, 1]
    
    # Display Results
    if prob > 0.5:
        st.error(f"High Risk Detected (Probability: {prob:.2%})")
    else:
        st.success(f"Safe Sample (Probability: {prob:.2%})")
