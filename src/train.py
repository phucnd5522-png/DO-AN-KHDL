"""Baseline, tinh chỉnh LightGBM và chọn ngưỡng trên Validation."""
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score)

CONFIG_KEYS = ["max_depth", "num_leaves", "learning_rate", "min_child_samples"]
CONFIGS = [dict(zip(CONFIG_KEYS, v)) for v in [
    (-1, 15, 0.03, 20), (-1, 31, 0.05, 20), (6, 15, 0.03, 50),
    (6, 31, 0.05, 20), (3, 7, 0.03, 20), (8, 31, 0.03, 50)]]
WEIGHTS = [0.5, 1.0, 2.0]


def train_baseline(X_train, y_train, X_val, y_val):
    model = LGBMClassifier(
        objective="binary", n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=1, metric="average_precision", random_state=42,
        n_jobs=-1, verbosity=-1)
    model.fit(X_train, y_train,
              eval_set=[(X_train, y_train), (X_val, y_val)],
              eval_names=["training", "validation"],
              eval_metric="average_precision", callbacks=[log_evaluation(0)])
    return model


def find_threshold(y_val, prob):
    """Ngưỡng cho F1 cao nhất trên Validation."""
    precision, recall, thresholds = precision_recall_curve(y_val, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[f1.argmax()])


def tune(X_train, y_train, X_val, y_val):
    """Trả về (bảng kết quả, model tốt nhất, ngưỡng tốt nhất)."""
    rows, best = [], None
    for config in CONFIGS:
        for weight in WEIGHTS:
            model = LGBMClassifier(
                objective="binary", n_estimators=3000, scale_pos_weight=weight,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=1.0, random_state=42, n_jobs=-1, verbosity=-1, **config)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      eval_metric="average_precision",
                      callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
            prob = model.predict_proba(X_val)[:, 1]
            threshold = find_threshold(y_val, prob)
            pred = prob >= threshold
            f1 = f1_score(y_val, pred, zero_division=0)
            ap = average_precision_score(y_val, prob)
            rows.append({
                **config, "scale_pos_weight": weight,
                "best_iteration": model.best_iteration_, "threshold": threshold,
                "f1": f1, "precision": precision_score(y_val, pred, zero_division=0),
                "recall": recall_score(y_val, pred, zero_division=0),
                "average_precision": ap})
            # Chọn theo F1, hòa thì xét Average Precision
            score = (round(f1, 8), ap)
            if best is None or score > best[0]:
                best = (score, model, threshold)
    table = pd.DataFrame(rows).sort_values(["f1", "average_precision"], ascending=False)
    return table, best[1], best[2]
