import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from lightgbm import LGBMClassifier, early_stopping

if not __package__:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.config import DEFAULT_PROCESSED_FILE, MODELS_DIR, PROCESSED_DATA_DIR

RANDOM_STATE = 42
MODEL_FILE = "lightgbm_ieee_cis.pkl"
EXPLAINABLE_MODEL_FILE = "lightgbm_explainable_ieee_cis.pkl"
ALERT_THRESHOLDS_FILE = "ieee_cis_alert_thresholds.json"
REVIEW_CAPACITY_PER_DAY = 100
EARLY_STOPPING_ROUNDS = 50
EXPLAINABLE_FEATURES = (
    "TransactionAmt",
    "ProductCD",
    "transaction_day",
    "transaction_hour",
    "card1_prior_txn_count",
    "card1_prior_avg_amount",
)


def load_processed_data():
    """Load IEEE-CIS arrays produced by src.preprocessing."""
    data_path = PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILE
    with np.load(data_path, allow_pickle=False) as data:
        required = {
            "X_train",
            "X_validation",
            "X_test",
            "y_train",
            "y_validation",
            "y_test",
            "validation_days",
            "feature_names",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                f"{data_path} is missing {sorted(missing)}; rerun python -m src.preprocessing."
            )
        return {name: data[name] for name in required}


def build_lightgbm() -> LGBMClassifier:
    """Build a model with enough trees for validation-based early stopping."""
    return LGBMClassifier(
        n_estimators=1_000,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.05,
        max_bin=127,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def threshold_for_review_capacity(
    probabilities: np.ndarray,
    validation_days: np.ndarray,
    capacity_per_day: int = REVIEW_CAPACITY_PER_DAY,
) -> float:
    """Choose a validation cutoff that keeps every active day within the review capacity."""
    if capacity_per_day < 1:
        raise ValueError("capacity_per_day must be at least 1.")
    if probabilities.ndim != 1 or probabilities.size != validation_days.size:
        raise ValueError("Validation probabilities and transaction days must be matching 1-D arrays.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities must all be finite.")
    active_days = np.unique(validation_days[np.isfinite(validation_days)])
    if probabilities.size == 0 or active_days.size == 0:
        raise ValueError("Validation probabilities and transaction days must not be empty.")

    daily_cutoffs = []
    for day in active_days:
        day_probabilities = probabilities[validation_days == day]
        if day_probabilities.size <= capacity_per_day:
            continue
        cutoff = np.partition(
            day_probabilities,
            day_probabilities.size - capacity_per_day,
        )[day_probabilities.size - capacity_per_day]
        if np.count_nonzero(day_probabilities >= cutoff) > capacity_per_day:
            cutoff = np.nextafter(cutoff, np.inf)
        daily_cutoffs.append(cutoff)
    return float(max(daily_cutoffs, default=0.0))


def _fit_with_early_stopping(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
) -> LGBMClassifier:
    model = build_lightgbm()
    model.fit(
        X_train,
        y_train,
        eval_X=X_validation,
        eval_y=y_validation,
        eval_metric="average_precision",
        callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def main() -> None:
    data = load_processed_data()
    feature_names = data["feature_names"].astype(str)
    explainable_indices = np.flatnonzero(np.isin(feature_names, EXPLAINABLE_FEATURES))
    missing_features = set(EXPLAINABLE_FEATURES).difference(feature_names)
    if missing_features:
        raise ValueError(
            f"Explainable feature set is incomplete: {sorted(missing_features)}. "
            "Rerun python -m src.preprocessing."
        )

    model_inputs = (
        ("LightGBM (Full Features)", data["X_train"], data["X_validation"], None),
        (
            "LightGBM (Explainable Features)",
            data["X_train"][:, explainable_indices],
            data["X_validation"][:, explainable_indices],
            explainable_indices,
        ),
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    thresholds = {
        "review_capacity_per_day": REVIEW_CAPACITY_PER_DAY,
        "thresholds": {},
    }

    for label, X_train, X_validation, feature_indices in model_inputs:
        start_time = time.time()
        model = _fit_with_early_stopping(
            X_train,
            data["y_train"],
            X_validation,
            data["y_validation"],
        )
        validation_probabilities = model.predict_proba(X_validation)[:, 1]
        threshold = threshold_for_review_capacity(
            validation_probabilities,
            data["validation_days"],
        )
        filename = EXPLAINABLE_MODEL_FILE if feature_indices is not None else MODEL_FILE
        model_path = MODELS_DIR / filename
        joblib.dump(model, model_path)
        thresholds["thresholds"][label] = threshold
        print(
            f"{label}: trained {model.best_iteration_} trees in "
            f"{time.time() - start_time:.2f}s; review threshold={threshold:.6f}"
        )
        print(f"Saved model to: {model_path}")

    threshold_path = MODELS_DIR / ALERT_THRESHOLDS_FILE
    threshold_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(f"Saved validation thresholds to: {threshold_path}")


if __name__ == "__main__":
    main()
