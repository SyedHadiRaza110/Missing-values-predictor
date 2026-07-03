# Missing Values Predictor

A Python toolkit for cleaning messy datasets and predicting customer churn — automatically fills missing values and trains a Random Forest classifier for churn prediction.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![pandas](https://img.shields.io/badge/pandas-data--cleaning-150458)
![scikit--learn](https://img.shields.io/badge/scikit--learn-machine--learning-F7931E)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

This project handles two common data science tasks:

1. **Missing Value Handling** — detects columns with missing data and fills them automatically (mean imputation for numeric columns, placeholder values for categorical/text columns).
2. **Churn Prediction** — trains a Random Forest classifier on the `Churn_Modelling.csv` dataset to predict whether a customer will churn.

Originally developed as a Jupyter notebook and refactored into a clean, reusable Python package with a command-line interface.

## Features

- 🧹 Automatic missing-value detection and imputation
- 🤖 Random Forest churn prediction model with accuracy & classification report
- 🖥️ Simple CLI for running either pipeline
- 📓 Original Jupyter notebook included for reference
- 🔧 Robust across pandas versions (handles both `object` and `StringDtype` columns)

## Project Structure
```
missing-values-predictor/
│
├── 📁 notebooks/
│   └── missing_values_predictor.ipynb    Original exploratory notebook
│
├── 📁 src/
│   ├── data_cleaning.py                  Missing-value detection & imputation
│   ├── churn_model.py                    Churn prediction pipeline (Random Forest)
│   └── main.py                           CLI entry point
│
├── 📁 data/
│   └── README.txt                        Instructions for adding Churn_Modelling.csv
│
├── 📁 outputs/                           Cleaned CSVs are saved here
│
├── 📄 requirements.txt                   Project dependencies
├── 📄 .gitignore
└── 📄 README.md
```
## Installation

```bash
git clone https://github.com/SyedHadiRaza110/missing-values-predictor.git
cd missing-values-predictor

python -m venv venv
source venv/bin/activate      

pip install -r requirements.txt
```

## Usage

### Clean a dataset (fill missing values)

Using your own CSV:
```bash
python src/main.py clean --input path/to/your_data.csv --output outputs/DATA.csv
```

Using the built-in demo dataset:
```bash
python src/main.py clean
```

### Train the churn prediction model

1. Download `Churn_Modelling.csv` and place it in the `data/` folder.
2. Run:
```bash
python src/main.py churn
```

This trains a `RandomForestClassifier` and prints accuracy along with a full classification report.

### Run the original notebook

```bash
jupyter notebook notebooks/missing_values_predictor.ipynb
```

## How It Works

**Missing value imputation strategy:**

| Column Type | Fill Strategy |
|---|---|
| Numeric (`int`, `float`) | Column mean |
| Text / Categorical | Placeholder value (`"Unknown"`) |

This is a fast, simple imputation approach — not a predictive model. For more advanced imputation, consider extending this project with `sklearn.impute.IterativeImputer` or a KNN-based imputer.

## Limitations

- `Churn_Modelling.csv` is not included and must be supplied by the user.
- Mean imputation can distort distributions in columns with many missing values or outliers.
- No automated test suite yet.

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

## License

This project is licensed under the MIT License.

## Author

**Syed Hadi Raza**
GitHub: [@SyedHadiRaza110](https://github.com/SyedHadiRaza110)
