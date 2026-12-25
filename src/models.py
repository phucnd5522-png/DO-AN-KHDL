from pathlib import Path
import sys
import time

import joblib
import numpy as np
from lightgbm import LGBMClassifier

if not __package__:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.config import DEFAULT_PROCESSED_FILE, MODELS_DIR, PROCESSED_DATA_DIR

RANDOM_STATE = 42
MODEL_FILE = "lightgbm_ieee_cis.pkl"


def load_processed_data():
    """Load IEEE-CIS arrays produced by src.preprocessing."""
    data_path = PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILE
    data = np.load(data_path, allow_pickle=False)
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"]


def get_scale_pos_weight(y_train: np.ndarray) -> float:
    """Return the negative-to-positive ratio for cost-sensitive LightGBM training."""
    negative_count = np.count_nonzero(y_train == 0)
    positive_count = np.count_nonzero(y_train == 1)
    if positive_count == 0 or negative_count == 0:
        raise ValueError("The training split must contain both fraud and non-fraud transactions.")
    return float(negative_count / positive_count)


def build_lightgbm(scale_pos_weight: float) -> LGBMClassifier:
    """Build a single histogram-based model for efficient tabular training."""
    return LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.1,
        max_bin=127,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        verbosity=-1,
    )


def main() -> None:
    X_train, _, y_train, _ = load_processed_data()
    ratio = get_scale_pos_weight(y_train)
    model = build_lightgbm(scale_pos_weight=ratio)

    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"LightGBM training completed in {time.time() - start_time:.2f}s")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / MODEL_FILE
    joblib.dump(model, model_path)
    print(f"Saved IEEE-CIS LightGBM model to: {model_path}")


if __name__ == "__main__":
    main()
