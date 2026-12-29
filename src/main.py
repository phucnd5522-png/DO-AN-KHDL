"""Chạy toàn bộ: python Src/main.py"""
import json

import pandas as pd

import preprocessing as pp
from evaluate import evaluate, save_eda_plots, save_model_plots
from train import find_threshold, train_baseline, tune

MODEL_DIR = pp.ROOT / "Model"
RESULT_DIR = pp.ROOT / "Result"


def main():
    for folder in [MODEL_DIR, RESULT_DIR, pp.DATA_PATH.parent]:
        folder.mkdir(parents=True, exist_ok=True)

    # 1. EDA và làm sạch
    raw = pp.load_raw()
    df = pp.clean_data(raw)
    df.to_csv(pp.DATA_PATH, index=False)
    (RESULT_DIR / "overview.json").write_text(json.dumps(pp.overview(raw, df)))
    corr = pp.correlation(df)
    for name, table in [("amount_stats", pp.amount_stats(raw)), ("day_stats", pp.day_stats(df)),
                        ("correlation", corr), ("skewness", pp.skewness(df))]:
        table.to_csv(RESULT_DIR / f"{name}.csv")
    save_eda_plots(df, corr, RESULT_DIR)

    # 2. Chia tập
    parts = pp.split_by_time(df)
    pp.split_summary(parts).to_csv(RESULT_DIR / "split.csv")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = map(pp.get_X_y, parts)

    # 3. Baseline và tinh chỉnh (chỉ dùng Validation)
    baseline = train_baseline(X_train, y_train, X_val, y_val)
    results, model, threshold = tune(X_train, y_train, X_val, y_val)
    results.to_csv(RESULT_DIR / "tuning_results.csv", index=False)

    # Ghi bằng Python vì LightGBM có thể không mở được đường dẫn có dấu trên Windows
    (MODEL_DIR / "lgbm_model.txt").write_text(
        model.booster_.model_to_string(), encoding="utf-8")
    (MODEL_DIR / "threshold.json").write_text(json.dumps({"threshold": threshold}))

    # 4. Đánh giá
    metrics = pd.DataFrame(
        [evaluate(baseline, X_val, y_val, 0.5),
         evaluate(model, X_val, y_val, threshold),
         evaluate(model, X_test, y_test, threshold)],
        index=["baseline_validation", "tuned_validation", "tuned_test"])
    metrics.to_csv(RESULT_DIR / "metrics.csv")
    save_model_plots(baseline, model, X_val, y_val, X_test, y_test, threshold, RESULT_DIR)

    print("Ngưỡng:", threshold)
    print(metrics.round(4))


if __name__ == "__main__":
    main()
