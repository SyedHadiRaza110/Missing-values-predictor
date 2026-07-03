"""
main.py

Command-line entry point for the project.

Usage:
    python src/main.py clean       # run the missing-value cleaning demo
    python src/main.py churn       # train/evaluate the churn model
                                    # (requires data/Churn_Modelling.csv)
"""

from __future__ import annotations

import argparse
import os
import sys

from churn_model import run_pipeline as run_churn_pipeline
from data_cleaning import handle_missing_values
import pandas as pd


def run_clean(input_csv: str | None, output_csv: str) -> None:
    """Load a CSV (or use the built-in demo data), clean it, and save the result."""
    if input_csv:
        df = pd.read_csv(input_csv)
    else:
        import numpy as np

        data = {
            "Customer_ID": [101, 102, 103, 104, 105],
            "Name": ["John Doe", "Jane Smith", None, "Alice Brown", None],
            "Age": [34, None, 28, None, 45],
            "Salary": ["$50,000", "$62,000", "75000", "48,000", "$50,000"],
        }
        df = pd.DataFrame(data)
        print("No --input given, using built-in demo dataset.\n")

    print("--- Before ---")
    print(df)
    print(df.isnull().sum())

    df = handle_missing_values(df)

    print("\n--- After ---")
    print(df)

    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved cleaned data to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Missing Values Predictor project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    clean_parser = subparsers.add_parser("clean", help="Fill missing values in a CSV")
    clean_parser.add_argument("--input", default=None, help="Path to input CSV")
    clean_parser.add_argument(
        "--output", default="outputs/DATA.csv", help="Path to save cleaned CSV"
    )

    subparsers.add_parser("churn", help="Train/evaluate the churn prediction model")

    args = parser.parse_args()

    if args.command == "clean":
        run_clean(args.input, args.output)
    elif args.command == "churn":
        run_churn_pipeline()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
