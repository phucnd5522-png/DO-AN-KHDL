# IEEE-CIS Fraud Detection

This project compares a full LightGBM fraud model with a smaller model limited to features that are easier to explain. The default input is `data/raw/train_transaction.csv`; a matching `train_identity.csv` in the same directory is joined automatically.

## Data access

The IEEE-CIS competition data is not included in this repository. Download it from the [Kaggle competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data), follow its current rules, and place the labeled transaction CSV and its optional identity CSV in `data/raw/`. The directory is ignored by Git to avoid redistributing competition data.

## Pipeline

1. Join labeled transaction and identity records on `TransactionID`.
2. Add relative day/hour features and prior-only card history (transaction count and average amount). Same-timestamp records do not contribute to one another's history.
3. Split chronologically into train (60%), validation (20%), and test (20%), keeping equal timestamps together. Fit categorical encoding on train only.
4. Train full and explainable LightGBM models with up to 1,000 trees and validation early stopping. The explainable model uses `TransactionAmt`, `ProductCD`, time fields, and prior card history; it excludes opaque identifiers and anonymized Vesta features.
5. Set each model's alert cutoff from validation scores so no validation day exceeds the review capacity of 100 cases. Change `REVIEW_CAPACITY_PER_DAY` in `src/models.py` to use another capacity. The reported test metrics use this validation-selected cutoff; actual alert volume can vary with data drift, and test data is never used to choose the cutoff.
6. Report test precision, recall, F1, ROC-AUC, and PR-AUC for both models. The inference page also shows per-transaction LightGBM feature contributions.

The official `test_transaction.csv` and `test_identity.csv` do not contain labels, so evaluation uses the chronological test holdout from the labeled training set. When inference uploads contain only a later period, card history starts with the first uploaded transaction; provide earlier history in the same upload when available.

## Run

From the project root:

```powershell
python -m src.preprocessing
python -m src.models
python -m src.evaluation
python -m streamlit run APP/app.py
```

Artifacts are written to `data/processed/`, `models/`, and `results/`. To use another labeled transaction CSV, pass its path to `python -m src.preprocessing`; the matching identity CSV is loaded from the same directory or can be specified with `--identity-path`.
