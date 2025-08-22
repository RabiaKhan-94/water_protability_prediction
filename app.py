# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Water Potability Classifier", page_icon="💧", layout="centered")

MODEL_PATH = Path(__file__).with_name('model.pkl')

FEATURES = ['ph','Hardness','Solids','Chloramines','Sulfate','Conductivity','Organic_carbon','Trihalomethanes','Turbidity']

@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        st.warning("Model file 'model.pkl' not found. Upload it in the left sidebar or run train_model.py locally and push the file.")
        return None
    pack = joblib.load(MODEL_PATH)
    return pack['model'], pack['features']

st.title("💧 Water Potability Prediction")
st.markdown("Predict whether water is potable (safe to drink) from lab-measured features.")

with st.sidebar:
    st.header("Model")
    uploaded = st.file_uploader("Upload model.pkl (optional)", type=['pkl'])
    if uploaded:
        with open(MODEL_PATH, 'wb') as f:
            f.write(uploaded.read())
        st.success("Uploaded model saved. Reloading...")
        st.experimental_rerun()
    st.markdown("---")
    st.write("Need a model? Run `python train_model.py` locally with the dataset to generate `model.pkl`.")

loaded = load_model()
if loaded is None:
    st.stop()
model, feature_list = loaded

st.subheader("Enter water sample measurements")
cols = st.columns(3)
defaults = dict(
    #ph=input("Enter the value of ph")
    ph = 7.0,
    Hardness=200.0,
    Solids=20000.0,
    Chloramines=7.0,
    Sulfate=330.0,
    Conductivity=400.0,
    Organic_carbon=15.0,
    Trihalomethanes=65.0,
    Turbidity=4.0
)

inputs = {}
for i, feat in enumerate(FEATURES):
    with cols[i % 3]:
        val = st.number_input(feat, value=float(defaults.get(feat, 0.0)))
        inputs[feat] = val

if st.button("Predict"):
    X = pd.DataFrame([inputs])[FEATURES]
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0][1])
        pred = int(proba >= 0.5)
        st.metric("Potability", "Potable ✅" if pred==1 else "Not Potable ❌")
        st.write(f"Estimated probability of potability: **{proba:.2%}**")
    else:
        pred = int(model.predict(X)[0])
        st.metric("Potability", "Potable ✅" if pred==1 else "Not Potable ❌")
    st.caption("This is a statistical model; always confirm with proper lab testing.")
