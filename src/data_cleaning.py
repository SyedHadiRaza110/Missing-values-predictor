"""
data_cleaning.py

Utilities for detecting and filling missing values in a pandas DataFrame.

Strategy:
    - Numeric columns (int64 / float64) -> filled with the column mean.
    - Categorical / text columns (object) -> filled with a placeholder value.

This mirrors the logic used in the original notebook
(notebooks/missing_values_predictor.ipynb), refactored into a reusable module.
"""

from __future__ import annotations

import pandas as pd


def find_missing_columns(df: pd.DataFrame) -> list[str]:
    """Return a list of column names that contain at least one missing value."""
    return [col for col in df.columns if df[col].isnull().sum() > 0]


def fill_missing_values(
    df: pd.DataFrame,
    missing_columns: list[str],
    categorical_fill_value: str = "Unknown",
) -> pd.DataFrame:
    """
    Fill missing values in the given columns.

    Numeric columns are filled with the column mean.
    Everything else (text/categorical columns) is filled with
    `categorical_fill_value`.

    Note: uses `pd.api.types.is_numeric_dtype` rather than comparing
    `dtype == "object"` directly, since newer pandas versions (2.x/3.x)
    default string columns to `StringDtype` instead of `object` — a
    plain `dtype == "object"` check silently skips those columns.

    Args:
        df: The DataFrame to clean (modified in place and returned).
        missing_columns: Columns to check/fill.
        categorical_fill_value: Placeholder used for missing text values.

    Returns:
        The same DataFrame with missing values filled.
    """
    for col in missing_columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(categorical_fill_value)
    return df


def handle_missing_values(
    df: pd.DataFrame,
    categorical_fill_value: str = "Unknown",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Detect and fill all missing values in a DataFrame.

    Args:
        df: The DataFrame to clean.
        categorical_fill_value: Placeholder used for missing text values.
        verbose: If True, prints a short status message.

    Returns:
        The cleaned DataFrame.
    """
    missing_columns = find_missing_columns(df)

    if not missing_columns:
        if verbose:
            print("No missing values found.")
        return df

    df = fill_missing_values(df, missing_columns, categorical_fill_value)

    if verbose:
        print(f"Filled missing values in columns: {missing_columns}")

    return df


if __name__ == "__main__":
    # Small demo using an inline messy dataset (same shape as the notebook example)
    import numpy as np

    data = {
        "Customer_ID": [101, 102, 103, 104, 105],
        "Name": ["John Doe", "Jane Smith", np.nan, "Alice Brown", np.nan],
        "Age": [34, np.nan, 28, np.nan, 45],
        "Salary": ["$50,000", "$62,000", "75000", "48,000", "$50,000"],
    }
    demo_df = pd.DataFrame(data)

    print("--- Before ---")
    print(demo_df)
    print(demo_df.isnull().sum())

    demo_df = handle_missing_values(demo_df)

    print("\n--- After ---")
    print(demo_df)
