"""
churn_model.py

Trains a RandomForestClassifier to predict customer churn ("Exited")
using the Churn_Modelling.csv dataset, refactored from the original
notebook (notebooks/missing_values_predictor.ipynb).

Expected input file: data/Churn_Modelling.csv
(A public dataset commonly used for churn-prediction tutorials —
place your copy in the data/ folder before running.)
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def load_data(path: str = "data/Churn_Modelling.csv") -> pd.DataFrame:
    """Load the raw churn dataset."""
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and encode the churn dataset:
      - Drops identifier columns not useful for modeling.
      - Encodes 'Geography' and 'Gender' as category codes.
    """
    df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1, errors="ignore")

    df["Geography"] = df["Geography"].astype("category").cat.codes
    df["Gender"] = df["Gender"].astype("category").cat.codes

    return df


def split_features_target(df: pd.DataFrame, target_col: str = "Exited"):
    """Split into features (X) and target (y). Assumes target is the last column."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def train_model(X_train, y_train, random_state: int = 42) -> RandomForestClassifier:
    """Train a RandomForestClassifier."""
    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: RandomForestClassifier, X_test, y_test) -> None:
    """Print accuracy and a full classification report."""
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))


def run_pipeline(data_path: str = "data/Churn_Modelling.csv") -> RandomForestClassifier:
    """Full pipeline: load -> preprocess -> split -> train -> evaluate."""
    df = load_data(data_path)
    df = preprocess(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)

    return model


if __name__ == "__main__":
    run_pipeline()
