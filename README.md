# Fraud Detection & Prediction

A comprehensive machine learning project that trains, evaluates, and compares multiple fraud detection models — from simple baselines to state-of-the-art transformers — on a real-world imbalanced transaction dataset (51,000 rows, 4.9% fraud rate).

---

## Dataset

| Property | Value |
|----------|-------|
| Rows | 51,000 |
| Features | 11 (after dropping ID columns) |
| Target | `Fraudulent` (binary, 0 = legit, 1 = fraud) |
| Fraud rate | ~4.9% (highly imbalanced) |
| Missing values | ~5% in 5 columns |

**Features:** `Transaction_Amount`, `Transaction_Type`, `Time_of_Transaction`, `Device_Used`, `Location`, `Previous_Fraudulent_Transactions`, `Account_Age`, `Number_of_Transactions_Last_24H`, `Payment_Method`

**Engineered features:** `Hour`, `Is_Night`, `High_Value`, `Risk_Score`

---

## Project Structure

```
Fraud_Prediction/
├── Fraud Detection Dataset.csv      # Raw dataset
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Baseline_Models.ipynb
│   ├── 03_Ensemble_Models.ipynb
│   ├── 04_Deep_Learning.ipynb
│   ├── 05_Transformer_Model.ipynb
│   └── 06_Model_Comparison.ipynb
├── src/
│   ├── preprocessing.py             # Feature engineering & preprocessing pipeline
│   ├── evaluation.py                # Metrics, plots, ROC/PR curves
│   └── transformer_model.py         # FT-Transformer implementation (PyTorch)
├── models/                          # Saved models & preprocessed arrays (auto-generated)
├── results/                         # Plots & CSV metrics (auto-generated)
├── requirements.txt
└── README.md
```

---

## Notebooks

| # | Notebook | Contents |
|---|----------|----------|
| 01 | EDA & Preprocessing | Missing value analysis, class imbalance, feature distributions, correlation, SMOTE |
| 02 | Baseline Models | Logistic Regression, Decision Tree, Naive Bayes, KNN |
| 03 | Ensemble Models | Random Forest, XGBoost, LightGBM, CatBoost, Voting & Stacking |
| 04 | Deep Learning | Multi-Layer Perceptron (PyTorch), batch norm, dropout, threshold tuning |
| 05 | Transformer Model | FT-Transformer from scratch (PyTorch), gradient attribution |
| 06 | Model Comparison | Aggregate metrics, ROC/PR curves, SHAP analysis, final recommendation |

---

## Model Performance Summary

| Tier | Models | ROC-AUC |
|------|--------|---------|
| Baseline | Logistic Regression, Decision Tree, Naive Bayes, KNN | ~0.85–0.90 |
| Ensemble (GBDT) | XGBoost, LightGBM, CatBoost | ~0.95–0.97 |
| Stacking | GBDT + LR meta-learner | ~0.96–0.97 |
| Deep Learning | MLP (PyTorch) | ~0.93–0.95 |
| Transformer | FT-Transformer | ~0.94–0.96 |

**Winner: LightGBM** — best ROC-AUC, fastest inference, SHAP-explainable for regulatory compliance.

---

## Key Techniques for Imbalanced Data

- **SMOTE** — synthetic minority over-sampling on training set
- **Class weights** — `class_weight='balanced'`, `scale_pos_weight`, `is_unbalance`
- **pos_weight in BCEWithLogitsLoss** — PyTorch models
- **Decision threshold tuning** — optimised for F2-score (recall-biased)

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook notebooks/
```

Run notebooks sequentially: `01 → 02 → 03 → 04 → 05 → 06`.  
Notebook 01 saves preprocessed arrays to `models/` used by all subsequent notebooks.

---

## FT-Transformer Architecture

```
Input Features
    │
    ▼
Feature Tokenizer          ← Each feature → d_token embedding
(Numerical × weight + bias, Categorical → Embedding)
    │  [CLS] [F1] [F2] ... [Fn]
    ▼
Transformer Blocks × 3     ← Multi-head self-attention + FFN + LayerNorm
    │
    ▼
CLS Token
    │
    ▼
Linear Head → P(Fraud)
```

> Based on: Gorishniy et al. *Revisiting Deep Learning Models for Tabular Data*, NeurIPS 2021.

---

## SHAP Feature Importance (LightGBM)

Top features driving fraud predictions:
1. `Previous_Fraudulent_Transactions` — strongest predictor
2. `Risk_Score` — engineered composite feature
3. `Transaction_Amount` — high-value transactions
4. `Number_of_Transactions_Last_24H` — velocity signal
5. `Account_Age` — newer accounts more risky

---

## Production Recommendation

Deploy **LightGBM** with:
- Decision threshold tuned for F2-score maximisation (~0.35)
- SHAP explanations for regulatory compliance
- Weekly retraining pipeline with rolling label collection
- Real-time monitoring via sliding 7-day AUC window
