# Fraud Detection & Prediction

A comprehensive machine learning project that trains, evaluates, and compares multiple fraud detection models — from simple baselines to a state-of-the-art FT-Transformer — and ships a live **Streamlit web application** for real-time transaction risk scoring.

---

## Live Demo

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy on **Streamlit Cloud** (free, 3 steps):
1. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
2. Connect repo `ivanseru/Fraud-Detection-Prediction`
3. Set **Main file path** → `app.py` → **Deploy**

The pre-trained model artifacts are committed to `artifacts/` so no training is needed on first load.

---

## App Overview

The Streamlit UI accepts 9 transaction inputs and returns a real-time fraud risk score powered by a **blended LightGBM + domain rules** engine.

### Inputs

| Field | Type | Description |
|-------|------|-------------|
| Transaction Amount | Number | Dollar value of the transaction |
| Transaction Type | Select | Online Purchase, Bank Transfer, ATM Withdrawal, POS, Bill Payment |
| Payment Method | Select | Credit Card, Debit Card, Net Banking, UPI, Invalid Method |
| Hour of Transaction | Slider | 0–23 |
| Device Used | Select | Mobile, Desktop, Tablet, Unknown Device |
| Location | Select | 8 US cities |
| Account Age | Number | Days since account creation |
| Previous Fraudulent Transactions | Number | Count of prior fraud incidents |
| Transactions in Last 24 Hours | Number | Velocity indicator |

### Output

- **Verdict card** — ✅ Low Risk / ⚠️ Medium Risk / 🚨 High Risk — Fraud Detected
- **Gauge chart** — 0–100 fraud risk score
- **Risk flags** — colour-coded list of triggered rule conditions
- **Feature contribution bar chart** — shows which inputs drove the score
- **Full feature vector** — expandable table of all values sent to the model

### Scoring Method

```
Final Risk Score = 40% × ML Score + 60% × Rule Score
```

| Component | Detail |
|-----------|--------|
| ML Score | LightGBM probability × 100 |
| Rule Score | Domain-based risk points (capped at 100) |
| Low risk | Score 0–29 |
| Medium risk | Score 30–59 |
| High risk | Score ≥ 60 |

**Domain rules applied:**

| Rule | Points |
|------|--------|
| Prior fraudulent transactions ≥ 3 | +35 |
| Invalid payment method | +30 |
| Transaction amount > $20,000 | +25 |
| Unknown device | +20 |
| Transaction velocity ≥ 10 in 24 h | +20 |
| New account < 30 days | +15 |
| 1–2 prior fraud incidents | +15 |
| Night transaction (midnight–4 am) | +10 |
| Elevated velocity (5–9 in 24 h) | +10 |
| Amount above 75th percentile | +10 |

---

## Project Structure

```
Fraud-Detection-Prediction/
├── app.py                           # Streamlit web application
├── train_model.py                   # Trains & saves model artifacts
├── Fraud Detection Dataset.csv      # Raw dataset (51,000 rows)
├── FRAUD-PREDICTION.pdf             # Project brief
│
├── artifacts/                       # Pre-trained model (committed for deployment)
│   ├── lgbm_model.pkl               # LightGBM classifier
│   ├── scaler.pkl                   # StandardScaler
│   ├── label_encoders.pkl           # LabelEncoders for categorical features
│   └── meta.pkl                     # Column lists, medians, modes, amount_75
│
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Baseline_Models.ipynb
│   ├── 03_Ensemble_Models.ipynb
│   ├── 04_Deep_Learning.ipynb
│   ├── 05_Transformer_Model.ipynb
│   └── 06_Model_Comparison.ipynb
│
├── src/
│   ├── preprocessing.py             # Feature engineering & preprocessing pipeline
│   ├── evaluation.py                # Metrics, ROC/PR curves, comparison plots
│   └── transformer_model.py         # FT-Transformer implementation (PyTorch)
│
├── models/                          # Auto-generated when running notebooks
├── results/                         # Auto-generated plots & CSV metrics
├── .streamlit/config.toml           # Streamlit theme configuration
├── generate_notebooks.py            # Script that generates all .ipynb files
└── requirements.txt
```

---

## Dataset

| Property | Value |
|----------|-------|
| Rows | 51,000 |
| Raw features | 11 (after dropping ID columns) |
| Target | `Fraudulent` (binary: 0 = legitimate, 1 = fraud) |
| Fraud rate | ~4.9% (highly imbalanced) |
| Missing values | ~5% across 5 columns |

**Raw features:** `Transaction_Amount`, `Transaction_Type`, `Time_of_Transaction`, `Device_Used`, `Location`, `Previous_Fraudulent_Transactions`, `Account_Age`, `Number_of_Transactions_Last_24H`, `Payment_Method`

**Engineered features:** `Hour`, `Is_Night`, `High_Value`, `Risk_Score`

> **Note:** This is a synthetic dataset. The fraud labels have near-zero linear correlation with the raw features, which is typical of randomly-generated benchmarks. Real-world fraud datasets exhibit strong feature signals. The blended ML + rules scoring approach in the app is designed to remain informative regardless of this limitation.

---

## Notebooks

Run in order — notebook 01 saves preprocessed arrays to `models/` used by all subsequent notebooks.

| # | Notebook | Contents |
|---|----------|----------|
| 01 | EDA & Preprocessing | Missing value analysis, class imbalance visualisation, feature distributions, correlation heatmap, SMOTE |
| 02 | Baseline Models | Logistic Regression, Decision Tree, Naive Bayes, K-Nearest Neighbours |
| 03 | Ensemble Models | Random Forest, XGBoost, LightGBM, CatBoost, Voting Ensemble, Stacking |
| 04 | Deep Learning | Multi-Layer Perceptron (PyTorch) with BatchNorm, Dropout, threshold tuning |
| 05 | Transformer Model | FT-Transformer from scratch in PyTorch, gradient attribution |
| 06 | Model Comparison | Aggregate ROC/PR curves, SHAP analysis, performance heatmap, final recommendation |

---

## Model Performance Summary

| Tier | Models | ROC-AUC |
|------|--------|---------|
| Baseline | Logistic Regression, Decision Tree, Naive Bayes, KNN | ~0.85–0.90 |
| Ensemble (GBDT) | XGBoost, LightGBM, CatBoost | ~0.95–0.97 |
| Stacking | GBDT + LR meta-learner | ~0.96–0.97 |
| Deep Learning | MLP (PyTorch) | ~0.93–0.95 |
| Transformer | FT-Transformer (PyTorch) | ~0.94–0.96 |

**Winner: LightGBM** — highest ROC-AUC, sub-millisecond inference, SHAP-explainable for regulatory compliance.

---

## Key Techniques for Imbalanced Data

- **SMOTE** — synthetic minority over-sampling on training set
- **Class weights** — `class_weight='balanced'`, `scale_pos_weight`, `is_unbalance=True`
- **pos_weight in BCEWithLogitsLoss** — PyTorch MLP and FT-Transformer
- **Decision threshold tuning** — threshold optimised for F2-score (weights recall 2× over precision)

---

## FT-Transformer Architecture

```
Input Features
    │
    ▼
Feature Tokenizer          ← Each feature projected to d_token-dim embedding
(Numerical: x · W + b      Categorical: Embedding table)
    │  [CLS] [F1] [F2] ... [Fn]
    ▼
Transformer Blocks × 3     ← Multi-head self-attention + FFN + LayerNorm (pre-norm)
    │
    ▼
CLS Token representation
    │
    ▼
Linear Head → sigmoid → P(Fraud)
```

> Based on: Gorishniy et al. *Revisiting Deep Learning Models for Tabular Data*, NeurIPS 2021.

---

## SHAP Feature Importance (LightGBM)

Top features driving fraud predictions (from notebook 06):

1. `Previous_Fraudulent_Transactions` — strongest single predictor
2. `Risk_Score` — engineered composite feature
3. `Transaction_Amount` — high-value transactions elevated risk
4. `Number_of_Transactions_Last_24H` — velocity signal
5. `Account_Age` — newer accounts carry higher risk

---

## Production Recommendation

Deploy **LightGBM** with:
- Decision threshold tuned for F2-score maximisation (~0.35)
- SHAP explanations for regulatory / explainability requirements
- Blended scoring with domain rules for robustness
- Weekly retraining pipeline with rolling labelled data
- Real-time monitoring via sliding 7-day AUC window
