import time
import joblib
import numpy as np
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import DEFAULT_PROCESSED_FILE, MODELS_DIR, PROCESSED_DATA_DIR

RANDOM_STATE = 42


def load_processed_data():
    """Load dữ liệu đã qua xử lý từ file .npz."""
    data_path = PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILE
    data = np.load(data_path, allow_pickle=True)
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"]


def get_scale_pos_weight(y_train: np.ndarray) -> float:
    """Tính tỷ lệ mất cân bằng lớp 0 / lớp 1 trên tập train."""
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    return float(neg_count / pos_count)


def build_xgboost(scale_pos_weight: float | None = None) -> XGBClassifier:
    params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "eval_metric": "aucpr",
    }
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return XGBClassifier(**params)


def build_lightgbm(scale_pos_weight: float | None = None) -> LGBMClassifier:
    params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return LGBMClassifier(**params)


def save_model(model, filename: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / filename
    joblib.dump(model, out_path)
    print(f"Đã lưu mô hình tại: {out_path}")


def main() -> None:
    X_train, _, y_train, _ = load_processed_data()
    ratio = get_scale_pos_weight(y_train)
    print(f"Tỷ lệ mất cân bằng (scale_pos_weight): {ratio:.2f}")

    # 1. Class Weight
    t0 = time.time()
    xgb_weighted = build_xgboost(scale_pos_weight=ratio).fit(X_train, y_train)
    print(f"Train XGBoost + Class Weight xong sau {time.time() - t0:.2f}s")
    save_model(xgb_weighted, "xgb_weighted.pkl")

    t0 = time.time()
    lgb_weighted = build_lightgbm(scale_pos_weight=ratio).fit(X_train, y_train)
    print(f"Train LightGBM + Class Weight xong sau {time.time() - t0:.2f}s")
    save_model(lgb_weighted, "lgb_weighted.pkl")

    # 2. Random Undersampling (tỷ lệ gian lận : bình thường = 1 : 10)
    rus = RandomUnderSampler(sampling_strategy=0.1, random_state=RANDOM_STATE)
    X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)
    print(f"Tập train sau RUS: {X_train_rus.shape}")

    t0 = time.time()
    xgb_rus = build_xgboost().fit(X_train_rus, y_train_rus)
    print(f"Train XGBoost + RUS xong sau {time.time() - t0:.2f}s")
    save_model(xgb_rus, "xgb_rus.pkl")

    t0 = time.time()
    lgb_rus = build_lightgbm().fit(X_train_rus, y_train_rus)
    print(f"Train LightGBM + RUS xong sau {time.time() - t0:.2f}s")
    save_model(lgb_rus, "lgb_rus.pkl")


if __name__ == "__main__":
    main()