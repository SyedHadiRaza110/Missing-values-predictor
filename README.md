# Missing Values Predictor

A small data-cleaning and modeling project with two parts:

1. **Missing value handler** — detects columns with missing data and
   fills them automatically (mean for numeric columns, a placeholder
   for text/categorical columns).
2. **Churn prediction model** — a RandomForestClassifier trained on the
   `Churn_Modelling.csv` dataset to predict customer churn (`Exited`).

Originally developed as a Jupyter notebook; this repo refactors that
notebook into a reusable Python project.

## Project Structure

```
missing-values-predictor/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── missing_values_predictor.ipynb   # original notebook
├── src/
│   ├── data_cleaning.py                 # missing-value handling logic
│   ├── churn_model.py                   # churn prediction pipeline
│   └── main.py                          # CLI entry point
├── data/
│   └── (put Churn_Modelling.csv here)
└── outputs/
    └── (cleaned CSVs are saved here)
```

## Setup

```bash
# 1. Clone / download the project, then move into it
cd missing-values-predictor

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

### Clean a CSV (fill missing values)

Using your own file:
```bash
python src/main.py clean --input path/to/your_data.csv --output outputs/DATA.csv
```

Using the built-in demo dataset (no `--input` needed):
```bash
python src/main.py clean
```

This prints a before/after summary of missing values and saves the
cleaned file to `outputs/DATA.csv` (or your chosen `--output` path).

### Train the churn prediction model

1. Download `Churn_Modelling.csv` and place it in `data/`.
2. Run:
```bash
python src/main.py churn
```
This trains a RandomForestClassifier and prints accuracy + a
classification report.

### Run the original notebook

```bash
jupyter notebook notebooks/missing_values_predictor.ipynb
```

## How the missing-value filling works

For each column that has at least one missing value:
- **Numeric columns** (`int64`, `float64`) → filled with the **column mean**.
- **Text/categorical columns** (`object`) → filled with a placeholder
  string (default: `"Unknown"`).

This is a simple, fast imputation strategy. It does **not** use a
predictive model to estimate missing values — for that, you'd want
something like `sklearn.impute.IterativeImputer` or a KNN-based imputer.
That's a natural next step if you want to extend this project.

## Notes / Limitations

- The churn dataset (`Churn_Modelling.csv`) is not included — you'll
  need to supply your own copy.
- Mean imputation can distort distributions if a column has many
  missing values or outliers (e.g. the `Age` column in the demo data
  contains a `-5` outlier that isn't corrected).
- No automated tests are included yet.

## License

Add a license of your choice (e.g. MIT) if you plan to share this publicly.
