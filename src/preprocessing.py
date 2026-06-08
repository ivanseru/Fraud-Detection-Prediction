"""Preprocessing utilities for Fraud Detection project."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Hour-of-day buckets from decimal time
    df['Hour'] = df['Time_of_Transaction'].apply(
        lambda x: int(x) % 24 if pd.notnull(x) else np.nan
    )
    df['Is_Night'] = df['Hour'].apply(
        lambda x: 1 if pd.notnull(x) and (x >= 22 or x <= 5) else (0 if pd.notnull(x) else np.nan)
    )

    # High-value flag
    amount_75 = df['Transaction_Amount'].quantile(0.75)
    df['High_Value'] = (df['Transaction_Amount'] > amount_75).astype(float)

    # Risk score from previous fraud history
    df['Risk_Score'] = (
        df['Previous_Fraudulent_Transactions'] * 0.4
        + df['Number_of_Transactions_Last_24H'] * 0.1
        + df['High_Value'] * 0.5
    )

    return df


def preprocess(df: pd.DataFrame, fit: bool = True, encoders: dict = None, scaler: object = None):
    """
    Returns X_processed (np.ndarray), y (np.ndarray), feature_names (list),
    and fitted encoders/scaler dicts for reuse on test sets.
    """
    df = df.copy()
    df = engineer_features(df)

    # Drop identifiers
    df.drop(columns=['Transaction_ID', 'User_ID'], inplace=True, errors='ignore')
    y = df.pop('Fraudulent').values

    # Categorical columns
    cat_cols = ['Transaction_Type', 'Device_Used', 'Location', 'Payment_Method']
    num_cols = [c for c in df.columns if c not in cat_cols]

    # Fill missing numerics with median
    for col in num_cols:
        median_val = df[col].median() if fit else encoders.get(f'median_{col}', df[col].median())
        if fit and encoders is not None:
            encoders[f'median_{col}'] = median_val
        df[col] = df[col].fillna(median_val)

    # Fill missing categoricals with mode
    for col in cat_cols:
        mode_val = df[col].mode()[0] if fit else encoders.get(f'mode_{col}', df[col].mode()[0])
        if fit and encoders is not None:
            encoders[f'mode_{col}'] = mode_val
        df[col] = df[col].fillna(mode_val)

    if fit:
        encoders = encoders or {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        scaler = StandardScaler()
        X = scaler.fit_transform(df[num_cols + cat_cols])
    else:
        for col in cat_cols:
            le = encoders[col]
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])
        X = scaler.transform(df[num_cols + cat_cols])

    feature_names = num_cols + cat_cols
    return X, y, feature_names, encoders, scaler


def get_train_test_split(X, y, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)


def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res, y_res
