from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

if not __package__:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.preprocessing import (
    _read_ieee_cis_archive,
    build_feature_dataframe,
    prepare_inference_features,
    preprocess,
    split_by_time,
)


class IEEEPreprocessingTests(unittest.TestCase):
    def test_preprocess_encodes_categories_and_splits_by_transaction_time(self):
        df = pd.DataFrame(
            {
                "TransactionID": range(20),
                "TransactionDT": range(86_400, 86_420),
                "TransactionAmt": [float(value) if value != 3 else np.nan for value in range(20)],
                "ProductCD": ["A"] * 16 + ["unseen"] * 4,
                "card1": [1000 + value % 3 for value in range(20)],
                "C1": [float(value) for value in range(20)],
                "isFraud": [value % 7 == 0 for value in range(20)],
            }
        )
        identity = pd.DataFrame(
            {
                "TransactionID": range(20),
                "DeviceType": ["mobile" if value % 2 else "desktop" for value in range(20)],
                "id_01": [str(value % 3) for value in range(20)],
            }
        )

        with redirect_stdout(StringIO()):
            (
                preprocessor,
                X_train,
                X_validation,
                X_test,
                y_train,
                y_validation,
                y_test,
                _,
                _,
            ) = preprocess(df.merge(identity, on="TransactionID", validate="one_to_one"))

        self.assertEqual(len(y_train), 12)
        self.assertEqual(len(y_validation), 4)
        self.assertEqual(len(y_test), 4)
        self.assertFalse(np.isinf(X_train).any())
        self.assertFalse(np.isinf(X_validation).any())
        self.assertFalse(np.isinf(X_test).any())
        self.assertEqual(X_train.shape[1], X_validation.shape[1])
        self.assertEqual(X_train.shape[1], X_test.shape[1])
        self.assertEqual(X_train.shape[1], len(preprocessor.get_feature_names_out()))
        self.assertEqual(int(y_train.sum() + y_validation.sum() + y_test.sum()), 3)

    def test_inference_handles_missing_identity_and_blank_text_columns(self):
        transactions = pd.DataFrame(
            {
                "TransactionID": range(20),
                "TransactionDT": range(86_400, 86_420),
                "TransactionAmt": [float(value + 1) for value in range(20)],
                "ProductCD": ["A"] * 20,
                "card1": [1000 + value % 3 for value in range(20)],
                "isFraud": [value % 7 == 0 for value in range(20)],
            }
        )
        identity = pd.DataFrame(
            {
                "TransactionID": range(20),
                "DeviceType": ["mobile" if value % 2 else "desktop" for value in range(20)],
                "id_01": [str(value % 3) for value in range(20)],
            }
        )
        with redirect_stdout(StringIO()):
            preprocessor = preprocess(transactions.merge(identity, on="TransactionID"))[0]

        inference_transactions = transactions.drop(columns="isFraud").iloc[:3].copy()
        features_without_identity, transformed_without_identity = prepare_inference_features(
            inference_transactions,
            None,
            preprocessor,
        )
        self.assertEqual(transformed_without_identity.shape[0], 3)
        self.assertTrue(features_without_identity["DeviceType"].isna().all())

        aliased_identity = pd.DataFrame(
            {
                "TransactionID": inference_transactions["TransactionID"],
                "DeviceType": ["mobile"] * 3,
                "id-01": ["0", "1", "2"],
            }
        )
        aliased_features, _ = prepare_inference_features(
            inference_transactions,
            aliased_identity,
            preprocessor,
        )
        self.assertEqual(aliased_features["id_01"].tolist(), ["0", "1", "2"])

        blank_identity = aliased_identity.copy()
        blank_identity["DeviceType"] = np.nan
        blank_identity["id-01"] = np.nan
        _, transformed_with_blank_text = prepare_inference_features(
            inference_transactions,
            blank_identity,
            preprocessor,
        )
        self.assertEqual(transformed_with_blank_text.shape, transformed_without_identity.shape)

    def test_inference_rejects_missing_core_transaction_columns(self):
        transactions = pd.DataFrame(
            {"TransactionID": [1], "TransactionDT": [100], "ProductCD": ["W"]}
        )

        with self.assertRaisesRegex(ValueError, "TransactionAmt"):
            prepare_inference_features(transactions, None, preprocessor=None)

    def test_card_history_uses_only_strictly_earlier_timestamps(self):
        df = pd.DataFrame(
            {
                "TransactionID": [1, 2, 3, 4],
                "TransactionDT": [2, 1, 1, 3],
                "TransactionAmt": [30.0, 10.0, 20.0, 40.0],
                "ProductCD": ["W"] * 4,
                "card1": [100] * 4,
            }
        )

        features = build_feature_dataframe(df)

        self.assertEqual(features["card1_prior_txn_count"].tolist(), [2, 0, 0, 3])
        self.assertTrue(features.loc[1:2, "card1_prior_avg_amount"].isna().all())
        self.assertEqual(features.loc[0, "card1_prior_avg_amount"], 15.0)
        self.assertEqual(features.loc[3, "card1_prior_avg_amount"], 20.0)

    def test_ieee_features_drop_id_and_add_relative_time_fields(self):
        df = pd.DataFrame(
            {
                "TransactionID": [10, 11],
                "TransactionDT": [86_400, 90_000],
                "TransactionAmt": [12.0, 15.0],
                "isFraud": [0, 1],
            }
        )

        features = build_feature_dataframe(df)

        self.assertNotIn("TransactionID", features.columns)
        self.assertEqual(features["transaction_day"].tolist(), [1, 1])
        self.assertEqual(features["transaction_hour"].tolist(), [0, 1])

    def test_time_split_rejects_invalid_ratio(self):
        df = pd.DataFrame(
            {"TransactionDT": [1, 2], "isFraud": [0, 1], "feature": [1.0, 2.0]}
        )

        with self.assertRaisesRegex(ValueError, "train_ratio"):
            split_by_time(df, train_ratio=1.0)

    def test_time_split_uses_sorted_timestamps_for_unsorted_rows(self):
        df = pd.DataFrame(
            {
                "TransactionDT": [4, 1, 3, 2, 5],
                "isFraud": [0, 0, 1, 0, 1],
                "feature": [4.0, 1.0, 3.0, 2.0, 5.0],
            }
        )

        (
            train_cut_time,
            validation_cut_time,
            X_train,
            X_validation,
            X_test,
            _,
            _,
            _,
        ) = split_by_time(df, train_ratio=0.6, validation_ratio=0.2)

        self.assertEqual(train_cut_time, 4)
        self.assertEqual(validation_cut_time, 5)
        self.assertEqual(set(X_train["TransactionDT"]), {1, 2, 3})
        self.assertEqual(set(X_validation["TransactionDT"]), {4})
        self.assertEqual(set(X_test["TransactionDT"]), {5})

    def test_archive_loader_joins_identity_rows(self):
        transactions = pd.DataFrame(
            {
                "TransactionID": [1, 2],
                "TransactionDT": [100, 200],
                "isFraud": [0, 1],
            }
        )
        identity = pd.DataFrame({"TransactionID": [2], "DeviceType": ["mobile"]})

        with TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "ieee-cis.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "train_transaction.csv",
                    transactions.to_csv(index=False),
                )
                archive.writestr("train_identity.csv", identity.to_csv(index=False))

            loaded = _read_ieee_cis_archive(archive_path)

        self.assertEqual(loaded.loc[1, "DeviceType"], "mobile")
        self.assertTrue(pd.isna(loaded.loc[0, "DeviceType"]))


if __name__ == "__main__":
    unittest.main()