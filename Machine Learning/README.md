# Machine Learning

Tabular machine learning workflows for the AI Decision Intelligence Platform. This module supports supervised classification and regression with preprocessing fitted as part of each model pipeline.

## Features

- Classification with logistic regression or random forest.
- Regression with linear regression or random forest.
- Numeric median imputation and scaling; categorical imputation and one-hot encoding.
- Held-out evaluation metrics, saved model artifacts, and batch prediction from CSV.
- Unknown categories and missing feature values are handled by the saved preprocessing pipeline.

## Install

From this directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On macOS or Linux, replace the Python executable path with `.venv/bin/python`.

## Train and predict

Train a classification model using the included example dataset:

```powershell
python -m ml_engine train --data data/sample_classification.csv --target approved --task classification --model random_forest --output models/approval.joblib
```

The command reports accuracy, balanced accuracy, macro precision, macro recall, and macro F1. For regression, use `--task regression`; the default model is linear regression and the reported metrics are MAE, RMSE, and R². Models can also be called directly from Python:

```python
import pandas as pd
from ml_engine import load_artifact, predict

model = load_artifact("models/approval.joblib")
new_rows = pd.DataFrame(
    [{"age": 30, "income": 45000, "loan_amount": 12000, "employment_type": "salaried"}]
)
print(predict(model, new_rows))
```

For batch predictions from a CSV:

```powershell
python -m ml_engine predict --model models/approval.joblib --data data/sample_new_applicants.csv --output models/predictions.csv
```

## Tests

```powershell
python -m pytest
```

Ten tests cover both task types, mixed feature preprocessing, saved model round trips, input validation, and the train/predict CLI flow.
