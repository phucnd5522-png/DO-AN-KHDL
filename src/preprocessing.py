"""Đọc dữ liệu thô, thống kê EDA, làm sạch và chia theo thời gian 7:1:2."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "Data" / "raw" / "creditcard.csv"
DATA_PATH = ROOT / "Data" / "Processed" / "Data_clean.csv"
V_COLS = [f"V{i}" for i in range(1, 29)]


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def clean_data(raw):
    """Bỏ dòng trùng và thêm cột Hour (0-23)."""
    df = raw.drop_duplicates().reset_index(drop=True)
    df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)
    return df


def overview(raw, df):
    dup = raw[raw.duplicated(keep=False)]
    return {
        "rows": len(raw), "cols": raw.shape[1],
        "fraud": int(raw["Class"].sum()), "missing": int(raw.isnull().sum().sum()),
        "dup_rows": len(dup), "dup_fraud": int(dup["Class"].sum()),
        "removed": len(raw) - len(df),
        "removed_fraud": int(raw["Class"].sum() - df["Class"].sum()),
        "clean_rows": len(df),
    }


def amount_stats(raw):
    return raw.groupby("Class")["Amount"].describe()


def day_stats(df):
    day = np.where(df["Time"] < 86400, "Ngày 1", "Ngày 2")
    out = df.groupby(day)["Class"].agg(["count", "sum", "mean"])
    out["mean"] *= 100
    out.columns = ["Tổng giao dịch", "Gian lận", "Tỷ lệ (%)"]
    return out


def correlation(df):
    corr = df[V_COLS + ["Amount", "Time"]].corrwith(df["Class"])
    return corr.sort_values(key=abs, ascending=False).to_frame("Tương quan")


def skewness(df):
    skew = df[V_COLS + ["Amount", "Time"]].skew()
    return skew.sort_values(key=abs, ascending=False).head(10).to_frame("Skew")


def split_by_time(df, train_ratio=0.7, val_ratio=0.1):
    assert df["Time"].is_monotonic_increasing, "Dữ liệu chưa xếp theo Time"
    train_cut = df.iloc[int(len(df) * train_ratio)]["Time"]
    val_cut = df.iloc[int(len(df) * round(train_ratio + val_ratio, 2))]["Time"]
    train = df[df["Time"] < train_cut]
    val = df[(df["Time"] >= train_cut) & (df["Time"] < val_cut)]
    test = df[df["Time"] >= val_cut]
    return train, val, test


def split_summary(parts):
    return pd.DataFrame(
        [{"Tổng": len(d), "Gian lận": int(d["Class"].sum()),
          "Tỷ lệ (%)": d["Class"].mean() * 100,
          "Time đầu": d["Time"].min(), "Time cuối": d["Time"].max()} for d in parts],
        index=["Train", "Validation", "Test"])


def get_X_y(data):
    return data.drop(columns=["Class", "Time"]), data["Class"]
