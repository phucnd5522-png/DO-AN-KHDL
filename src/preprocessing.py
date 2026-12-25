import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder

if not __package__:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.config import (
    DEFAULT_PROCESSED_FILE,
    DEFAULT_RAW_FILE,
    PREPROCESSOR_FILE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

RANDOM_STATE = 42
TRAIN_RATIO = 0.8
IEEE_CIS_CATEGORICAL_COLUMNS = {
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
} | {f"id_{column:02d}" for column in range(12, 39)}


def _read_ieee_cis_archive(path: Path) -> pd.DataFrame:
    """Load labeled IEEE-CIS transactions and join their optional identity records."""
    with ZipFile(path) as archive:
        members = {Path(name).name: name for name in archive.namelist()}
        transaction_member = members.get("train_transaction.csv")
        if transaction_member is None:
            raise ValueError(f"{path} does not contain train_transaction.csv")

        with archive.open(transaction_member) as transaction_file:
            transactions = pd.read_csv(transaction_file, low_memory=True)

        identity_member = members.get("train_identity.csv")
        if identity_member is not None:
            with archive.open(identity_member) as identity_file:
                identity = pd.read_csv(identity_file, low_memory=True)
            transactions = transactions.merge(
                identity,
                on="TransactionID",
                how="left",
                validate="one_to_one",
            )

    return transactions


def _load_raw_data(data_path: Path, identity_path: Path | None = None) -> pd.DataFrame:
    if data_path.suffix.lower() == ".zip":
        if identity_path is not None:
            raise ValueError("An identity CSV cannot be supplied separately when using a ZIP archive.")
        return _read_ieee_cis_archive(data_path)

    df = pd.read_csv(data_path, low_memory=True)
    if "TransactionID" in df.columns and identity_path is None:
        sibling_identity = data_path.with_name("train_identity.csv")
        if sibling_identity.exists():
            identity_path = sibling_identity

    if identity_path is not None:
        identity = pd.read_csv(identity_path, low_memory=True)
        df = df.merge(identity, on="TransactionID", how="left", validate="one_to_one")

    return df


def build_feature_dataframe(
    df: pd.DataFrame,
    identity_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build model features from IEEE-CIS transaction and optional identity data."""
    required_columns = {"TransactionID", "TransactionDT"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"IEEE-CIS data must include {sorted(required_columns)}.")

    filtered = df.copy()
    if identity_df is not None:
        filtered = filtered.merge(
            identity_df,
            on="TransactionID",
            how="left",
            validate="one_to_one",
        )
    filtered["transaction_day"] = filtered["TransactionDT"] // 86_400
    filtered["transaction_hour"] = (filtered["TransactionDT"] % 86_400) // 3_600
    filtered = filtered.drop(columns=["TransactionID"])
    numeric_columns = filtered.select_dtypes(include="number").columns
    filtered[numeric_columns] = filtered[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return filtered


def split_by_time(df_clean: pd.DataFrame, train_ratio: float = TRAIN_RATIO):
    """Split chronologically, keeping transactions with the same timestamp together."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if "isFraud" not in df_clean.columns:
        raise ValueError("The training data must include the isFraud target column.")

    time_column = "TransactionDT"
    if time_column not in df_clean.columns or len(df_clean) < 2:
        raise ValueError("At least two labeled rows with a time column are required.")

    split_idx = int(len(df_clean) * train_ratio)
    cut_time = int(np.sort(df_clean[time_column].to_numpy())[split_idx])
    train_df = df_clean[df_clean[time_column] < cut_time]
    test_df = df_clean[df_clean[time_column] >= cut_time]
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Cannot split data at {time_column}={cut_time}; "
            "choose a different train_ratio or provide more distinct timestamps."
        )

    feature_cols = [c for c in df_clean.columns if c not in ("isFraud", "TransactionID")]
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df["isFraud"]
    y_test = test_df["isFraud"]
    return cut_time, X_train, X_test, y_train, y_test


def _build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    categorical_columns = [
        column
        for column in X_train.columns
        if (
            pd.api.types.is_object_dtype(X_train[column].dtype)
            or isinstance(X_train[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(X_train[column].dtype)
            or column in IEEE_CIS_CATEGORICAL_COLUMNS
        )
    ]
    numeric_columns = [
        column
        for column in X_train.columns
        if column not in categorical_columns
    ]

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", "passthrough", numeric_columns))
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                categorical_columns,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def preprocess(df: pd.DataFrame):
    df_clean = build_feature_dataframe(df)
    cut_time, X_train, X_test, y_train, y_test = split_by_time(df_clean)

    empty_columns = X_train.columns[X_train.isna().all()].tolist()
    if empty_columns:
        X_train = X_train.drop(columns=empty_columns)
        X_test = X_test.drop(columns=empty_columns)

    preprocessor = _build_preprocessor(X_train)
    X_train_processed = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    X_test_processed = np.asarray(preprocessor.transform(X_test), dtype=np.float32)

    print(f"Mốc cắt TransactionDT: {cut_time}")
    print(f"Train shape: {X_train_processed.shape} | Fraud: {y_train.sum()} ({y_train.mean()*100:.3f}%)")
    print(f"Test shape:  {X_test_processed.shape} | Fraud: {y_test.sum()} ({y_test.mean()*100:.3f}%)")

    return preprocessor, X_train_processed, X_test_processed, y_train, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu IEEE-CIS.")
    parser.add_argument(
        "data_path",
        nargs="?",
        help="Đường dẫn CSV/ZIP IEEE-CIS (mặc định lấy từ config).",
    )
    parser.add_argument(
        "--identity-path",
        help="CSV identity IEEE-CIS nếu file transaction được giải nén riêng.",
    )
    args = parser.parse_args()

    data_path = Path(args.data_path).expanduser().resolve() if args.data_path else (RAW_DATA_DIR / DEFAULT_RAW_FILE)
    identity_path = Path(args.identity_path).expanduser().resolve() if args.identity_path else None
    print(f"Đang load dữ liệu từ: {data_path}")

    df = _load_raw_data(data_path, identity_path)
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
