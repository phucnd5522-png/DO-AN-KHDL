import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DEFAULT_PROCESSED_FILE,
    DEFAULT_RAW_FILE,
    PREPROCESSOR_FILE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

RANDOM_STATE = 42
TRAIN_RATIO = 0.8
COLUMNS_TO_DROP = ["nameOrig", "nameDest", "isFlaggedFraud"]
ALLOWED_TYPES = ["TRANSFER", "CASH_OUT"]


def build_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Lọc loại giao dịch, xóa cột thừa và tạo đặc trưng giống notebook."""
    filtered = df[df["type"].isin(ALLOWED_TYPES)].copy()
    filtered = filtered.drop(columns=[c for c in COLUMNS_TO_DROP if c in filtered.columns])
    filtered = filtered.sort_values("step").reset_index(drop=True)

    # Feature engineering giống eda_data.ipynb
    filtered["errorBalanceOrig"] = (
        filtered["newbalanceOrig"] + filtered["amount"] - filtered["oldbalanceOrg"]
    )
    filtered["errorBalanceDest"] = (
        filtered["oldbalanceDest"] + filtered["amount"] - filtered["newbalanceDest"]
    )
    filtered["hour_of_day"] = filtered["step"] % 24

    # Mã hóa cột type
    filtered["type"] = filtered["type"].map({"TRANSFER": 0, "CASH_OUT": 1})
    return filtered


def split_by_time(df_clean: pd.DataFrame, train_ratio: float = TRAIN_RATIO):
    """Chia train/test theo mốc step để tránh rò rỉ dữ liệu tương lai."""
    split_idx = int(len(df_clean) * train_ratio)
    cut_step = int(df_clean.loc[split_idx, "step"])

    train_df = df_clean[df_clean["step"] < cut_step]
    test_df = df_clean[df_clean["step"] >= cut_step]

    feature_cols = [c for c in df_clean.columns if c not in ["isFraud", "step"]]
    X_train = train_df[feature_cols]
    y_train = train_df["isFraud"]
    X_test = test_df[feature_cols]
    y_test = test_df["isFraud"]

    return cut_step, X_train, X_test, y_train, y_test


def preprocess(df: pd.DataFrame):
    df_clean = build_feature_dataframe(df)
    cut_step, X_train, X_test, y_train, y_test = split_by_time(df_clean)

    scale_columns = ["amount", "hour_of_day"]
    numeric_columns = [col for col in X_train.columns if col not in scale_columns]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "scaled",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                scale_columns,  
            ),
            ("numeric", SimpleImputer(strategy="median"), numeric_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print(f"Mốc cắt step: {cut_step} (ngày thứ {cut_step // 24})")
    print(f"Train shape: {X_train_processed.shape} | Fraud: {y_train.sum()} ({y_train.mean()*100:.3f}%)")
    print(f"Test shape:  {X_test_processed.shape} | Fraud: {y_test.sum()} ({y_test.mean()*100:.3f}%)")

    return preprocessor, X_train_processed, X_test_processed, y_train, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu PaySim.")
    parser.add_argument(
        "data_path",
        nargs="?",
        help="Đường dẫn tới file CSV raw (mặc định lấy từ config).",
    )
    args = parser.parse_args()

    data_path = Path(args.data_path).expanduser().resolve() if args.data_path else (RAW_DATA_DIR / DEFAULT_RAW_FILE)
    print(f"Đang load dữ liệu từ: {data_path}")

    df = pd.read_csv(data_path)
    preprocessor, X_train_proc, X_test_proc, y_train, y_test = preprocess(df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor_path = PROCESSED_DATA_DIR / PREPROCESSOR_FILE
    data_path_out = PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILE

    joblib.dump(preprocessor, preprocessor_path)
    np.savez_compressed(
        data_path_out,
        X_train=X_train_proc,
        X_test=X_test_proc,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
    )

    print(f"Đã lưu preprocessor tại: {preprocessor_path}")
    print(f"Đã lưu dữ liệu xử lý tại: {data_path_out}")


if __name__ == "__main__":
    main()