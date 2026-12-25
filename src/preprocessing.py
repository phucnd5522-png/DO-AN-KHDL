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
TRAIN_RATIO = 0.6
VALIDATION_RATIO = 0.2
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
    filtered = _add_card_history_features(filtered)
    filtered["transaction_day"] = filtered["TransactionDT"] // 86_400
    filtered["transaction_hour"] = (filtered["TransactionDT"] % 86_400) // 3_600
    filtered = filtered.drop(columns=["TransactionID"])
    numeric_columns = filtered.select_dtypes(include="number").columns
    filtered[numeric_columns] = filtered[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return filtered


def _add_card_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add card-level counts and mean amounts using only strictly earlier timestamps."""
    row_count = len(df)
    df["card1_prior_txn_count"] = np.zeros(row_count, dtype=np.int32)
    df["card1_prior_avg_amount"] = np.full(row_count, np.nan, dtype=np.float64)
    if not {"card1", "TransactionDT", "TransactionAmt"}.issubset(df.columns):
        return df

    history = df[["card1", "TransactionDT", "TransactionAmt"]].copy()
    history["_row_pos"] = np.arange(row_count)
    history["TransactionAmt"] = pd.to_numeric(history["TransactionAmt"], errors="coerce")
    history["TransactionAmt"] = history["TransactionAmt"].replace([np.inf, -np.inf], np.nan)
    history = history.dropna(subset=["card1", "TransactionDT"])
    if history.empty:
        return df

    by_time = (
        history.groupby(["card1", "TransactionDT"], sort=True, dropna=True)
        .agg(
            transaction_count=("TransactionDT", "size"),
            amount_sum=("TransactionAmt", "sum"),
            amount_count=("TransactionAmt", "count"),
        )
        .reset_index()
    )
    by_time = by_time.sort_values(["card1", "TransactionDT"], kind="mergesort")
    by_card = by_time.groupby("card1", sort=False, dropna=True)
    by_time["prior_txn_count"] = (
        by_card["transaction_count"].cumsum() - by_time["transaction_count"]
    )
    prior_amount_sum = by_card["amount_sum"].cumsum() - by_time["amount_sum"]
    prior_amount_count = by_card["amount_count"].cumsum() - by_time["amount_count"]
    by_time["prior_avg_amount"] = prior_amount_sum.div(prior_amount_count.where(prior_amount_count > 0))

    history = history.merge(
        by_time[["card1", "TransactionDT", "prior_txn_count", "prior_avg_amount"]],
        on=["card1", "TransactionDT"],
        how="left",
        validate="many_to_one",
    )
    row_positions = history["_row_pos"].to_numpy(dtype=np.intp)
    df.iloc[row_positions, df.columns.get_loc("card1_prior_txn_count")] = (
        history["prior_txn_count"].to_numpy(dtype=np.int32)
    )
    df.iloc[row_positions, df.columns.get_loc("card1_prior_avg_amount")] = (
        history["prior_avg_amount"].to_numpy(dtype=np.float64)
    )
    return df


INFERENCE_REQUIRED_COLUMNS = {
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
}


def prepare_inference_features(
    transactions: pd.DataFrame,
    identity: pd.DataFrame | None,
    preprocessor,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Validate IEEE-CIS inputs and transform them using a fitted preprocessor."""
    missing_columns = sorted(INFERENCE_REQUIRED_COLUMNS.difference(transactions.columns))
    if missing_columns:
        raise ValueError(f"Transaction CSV is missing required columns: {missing_columns}.")

    if identity is not None:
        if "TransactionID" not in identity.columns:
            raise ValueError("Identity CSV is missing required column: TransactionID.")
        identity = identity.rename(columns=lambda column: column.replace("id-", "id_"))
        if identity.columns.duplicated().any():
            raise ValueError("Identity CSV has duplicate columns after normalizing id- names.")

    features = build_feature_dataframe(transactions, identity)
    features = features.drop(columns=["isFraud"], errors="ignore")
    features = features.reindex(columns=preprocessor.feature_names_in_)

    categorical = preprocessor.named_transformers_.get("categorical")
    if categorical is not None:
        categorical_columns = next(
            columns for name, _, columns in preprocessor.transformers_ if name == "categorical"
        )
        text_columns = [
            column
            for column, known in zip(categorical_columns, categorical.categories_)
            if known.dtype == object
        ]
        features[text_columns] = features[text_columns].astype(object)

    return features, preprocessor.transform(features)


def split_by_time(
    df_clean: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
):
    """Split chronologically into train, validation, and test without splitting equal timestamps."""
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio and validation_ratio must be positive and sum to less than 1.")
    if "isFraud" not in df_clean.columns:
        raise ValueError("The training data must include the isFraud target column.")

    time_column = "TransactionDT"
    if time_column not in df_clean.columns or len(df_clean) < 3:
        raise ValueError("At least three labeled rows with a time column are required.")

    sorted_times = np.sort(df_clean[time_column].to_numpy())
    train_cut_time = int(sorted_times[int(len(df_clean) * train_ratio)])
    validation_cut_time = int(
        sorted_times[int(len(df_clean) * (train_ratio + validation_ratio))]
    )
    train_df = df_clean[df_clean[time_column] < train_cut_time]
    validation_df = df_clean[
        (df_clean[time_column] >= train_cut_time)
        & (df_clean[time_column] < validation_cut_time)
    ]
    test_df = df_clean[df_clean[time_column] >= validation_cut_time]
    if train_df.empty or validation_df.empty or test_df.empty:
        raise ValueError(
            f"Cannot split data at {time_column}={train_cut_time} and "
            f"{validation_cut_time}; choose different ratios or provide more distinct timestamps."
        )

    feature_cols = [c for c in df_clean.columns if c not in ("isFraud", "TransactionID")]
    X_train = train_df[feature_cols]
    X_validation = validation_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df["isFraud"]
    y_validation = validation_df["isFraud"]
    y_test = test_df["isFraud"]
    return (
        train_cut_time,
        validation_cut_time,
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    )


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
    (
        train_cut_time,
        validation_cut_time,
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = split_by_time(df_clean)

    empty_columns = X_train.columns[X_train.isna().all()].tolist()
    if empty_columns:
        X_train = X_train.drop(columns=empty_columns)
        X_validation = X_validation.drop(columns=empty_columns)
        X_test = X_test.drop(columns=empty_columns)

    preprocessor = _build_preprocessor(X_train)
    X_train_processed = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    X_validation_processed = np.asarray(preprocessor.transform(X_validation), dtype=np.float32)
    X_test_processed = np.asarray(preprocessor.transform(X_test), dtype=np.float32)

    print(f"Mốc cắt train/validation TransactionDT: {train_cut_time}")
    print(f"Mốc cắt validation/test TransactionDT: {validation_cut_time}")
    print(f"Train shape: {X_train_processed.shape} | Fraud: {y_train.sum()} ({y_train.mean()*100:.3f}%)")
    print(
        f"Validation shape: {X_validation_processed.shape} | "
        f"Fraud: {y_validation.sum()} ({y_validation.mean()*100:.3f}%)"
    )
    print(f"Test shape:  {X_test_processed.shape} | Fraud: {y_test.sum()} ({y_test.mean()*100:.3f}%)")

    return (
        preprocessor,
        X_train_processed,
        X_validation_processed,
        X_test_processed,
        y_train,
        y_validation,
        y_test,
        X_validation["transaction_day"].to_numpy(),
        preprocessor.get_feature_names_out().astype(str),
    )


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
    (
        preprocessor,
        X_train_proc,
        X_validation_proc,
        X_test_proc,
        y_train,
        y_validation,
        y_test,
        validation_days,
        feature_names,
    ) = preprocess(df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor_path = PROCESSED_DATA_DIR / PREPROCESSOR_FILE
    data_path_out = PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILE

    joblib.dump(preprocessor, preprocessor_path)
    np.savez_compressed(
        data_path_out,
        X_train=X_train_proc,
        X_validation=X_validation_proc,
        X_test=X_test_proc,
        y_train=y_train.to_numpy(),
        y_validation=y_validation.to_numpy(),
        y_test=y_test.to_numpy(),
        validation_days=validation_days,
        feature_names=feature_names,
    )

    print(f"Đã lưu preprocessor tại: {preprocessor_path}")
    print(f"Đã lưu dữ liệu xử lý tại: {data_path_out}")


if __name__ == "__main__":
    main()
