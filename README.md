# Water Potability – Streamlit App

This repository contains:
- `train_model.py` — trains a RandomForest model and saves `model.pkl`.
- `app.py` — Streamlit app that loads `model.pkl` and makes predictions.
- `requirements.txt` — dependencies for Streamlit Cloud.

## 1) Train the model locally
1. Place `water_potability.csv` (the standard Kaggle dataset) in this folder.
2. Create & activate a virtual environment (optional).
3. Install deps: `pip install -r requirements.txt scikit-learn joblib`
4. Run training: `python train_model.py`
5. Confirm `model.pkl` is created.

## 2) Run the app locally
```
streamlit run app.py
```

## 3) Deploy to Streamlit Cloud
1. Push these files (and `model.pkl`) to a GitHub repo.
2. Go to https://share.streamlit.io/ and sign in.
3. Click **Deploy an app** → select your repo, branch, and set Main file path to `app.py`.
4. (Optional) Under **Advanced settings**, set Python version if needed.
5. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically.

### Notes
- The app expects `model.pkl` in the repo root. You can also upload a model via the sidebar at runtime.
- The model pipeline includes mean-imputation + RandomForest. It does **not** use SMOTE at inference time.
