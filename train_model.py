"""
Train the LightGBM fraud detection model and persist all artifacts
needed by the Streamlit app.

Run once before starting the app (or the app auto-runs this on first load).
"""

import os, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
import joblib

ARTIFACTS_DIR = "artifacts"
DATA_PATH     = "Fraud Detection Dataset.csv"
RANDOM_STATE  = 42


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Hour"]     = df["Time_of_Transaction"].apply(lambda x: int(x) % 24 if pd.notnull(x) else np.nan)
    df["Is_Night"] = df["Hour"].apply(lambda x: 1 if pd.notnull(x) and (x >= 22 or x <= 5) else (0 if pd.notnull(x) else np.nan))
    amount_75      = df["Transaction_Amount"].quantile(0.75)
    df["High_Value"]  = (df["Transaction_Amount"] > amount_75).astype(float)
    df["Risk_Score"]  = (
        df["Previous_Fraudulent_Transactions"] * 0.4
        + df["Number_of_Transactions_Last_24H"] * 0.1
        + df["High_Value"] * 0.5
    )
    return df, amount_75


def train_and_save():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("Loading dataset…")
    df = pd.read_csv(DATA_PATH)
    df, amount_75 = engineer_features(df)
    df.drop(columns=["Transaction_ID", "User_ID"], inplace=True, errors="ignore")
    y = df.pop("Fraudulent").values

    CAT_COLS = ["Transaction_Type", "Device_Used", "Location", "Payment_Method"]
    NUM_COLS = [c for c in df.columns if c not in CAT_COLS]

    # Imputation
    medians, modes = {}, {}
    for col in NUM_COLS:
        medians[col] = df[col].median()
        df[col] = df[col].fillna(medians[col])
    for col in CAT_COLS:
        modes[col] = df[col].mode()[0]
        df[col] = df[col].fillna(modes[col])

    # Label encoding
    le_dict = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    # Scaling
    all_cols = NUM_COLS + CAT_COLS
    scaler   = StandardScaler()
    X        = scaler.fit_transform(df[all_cols])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Train LightGBM
    print("Training LightGBM…")
    model = LGBMClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.05,
        num_leaves=63, min_child_samples=20,
        is_unbalance=True, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    )
    model.fit(X_train, y_train)

    # Evaluate
    from sklearn.metrics import roc_auc_score, f1_score
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.35).astype(int)
    print(f"  ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"  F1      : {f1_score(y_test, y_pred):.4f}")

    # Save all artifacts
    joblib.dump(model, os.path.join(ARTIFACTS_DIR, "lgbm_model.pkl"))
    joblib.dump(scaler,  os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    with open(os.path.join(ARTIFACTS_DIR, "label_encoders.pkl"), "wb") as f:
        pickle.dump(le_dict, f)
    artifacts = {
        "medians":   medians,
        "modes":     modes,
        "amount_75": float(amount_75),
        "num_cols":  NUM_COLS,
        "cat_cols":  CAT_COLS,
        "all_cols":  all_cols,
        "feature_names": all_cols,
    }
    with open(os.path.join(ARTIFACTS_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(artifacts, f)

    print(f"Artifacts saved to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    train_and_save()
