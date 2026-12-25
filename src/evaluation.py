import json
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

if not __package__:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.config import (
    DEFAULT_PROCESSED_FILE,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
)
from src.models import (
    ALERT_THRESHOLDS_FILE,
    EXPLAINABLE_FEATURES,
)

MODEL_FILES = {
    "LightGBM (Full Features)": "lightgbm_ieee_cis.pkl",
    "LightGBM (Explainable Features)": "lightgbm_explainable_ieee_cis.pkl",
}
METRICS_FILE = "ieee_cis_metrics.csv"
ROC_CURVE_FILE = "ieee_cis_roc_curve.png"
PR_CURVE_FILE = "ieee_cis_pr_curve.png"
CONFUSION_MATRIX_PREFIX = "ieee_cis_confusion_matrix"


def load_test_and_models():
    with np.load(PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILE, allow_pickle=False) as data:
        X_test = data["X_test"]
        y_test = data["y_test"]
        feature_names = data["feature_names"].astype(str)

    models = {}
    for label, filename in MODEL_FILES.items():
        model_path = MODELS_DIR / filename
        if model_path.exists():
            models[label] = joblib.load(model_path)
    thresholds_path = MODELS_DIR / ALERT_THRESHOLDS_FILE
    if models and not thresholds_path.exists():
        raise FileNotFoundError(
            f"Missing validation thresholds at {thresholds_path}; rerun python -m src.models."
        )
    thresholds = {}
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))["thresholds"]
    return X_test, y_test, models, thresholds, feature_names


def evaluate_model(
    model_name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    review_capacity_per_day: int,
) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(np.int8)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print(f"\n{'=' * 55}")
    print(f"ĐÁNH GIÁ MÔ HÌNH: {model_name}")
    print(f"{'=' * 55}")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return {
        "Mô hình": model_name,
        "Precision (Lớp 1)": round(report["1"]["precision"], 4),
        "Recall (Lớp 1)": round(report["1"]["recall"], 4),
        "F1-Score (Lớp 1)": round(report["1"]["f1-score"], 4),
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC": round(pr_auc, 4),
        "Ngưỡng cảnh báo": round(threshold, 6),
        "Số cảnh báo": int(y_pred.sum()),
        "Sức chứa xem xét/ngày": review_capacity_per_day,
    }


def plot_confusion_matrix(
    model_name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    save_dir: Path,
) -> None:
    y_pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(np.int8)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
    )
    plt.title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold")
    plt.ylabel("Thực tế")
    plt.xlabel("Dự đoán")

    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    save_path = save_dir / f"{CONFUSION_MATRIX_PREFIX}_{safe_name}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu biểu đồ tại: {save_path}")


def plot_roc_curve(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_dir: Path,
    feature_names: np.ndarray,
) -> None:
    plt.figure(figsize=(8, 6))
    for name, model in models_dict.items():
        model_X_test = X_test
        if name == "LightGBM (Explainable Features)":
            model_X_test = X_test[:, np.isin(feature_names, EXPLAINABLE_FEATURES)]
        y_prob = model.predict_proba(model_X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LightGBM ROC Curve", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)

    save_path = save_dir / ROC_CURVE_FILE
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu biểu đồ tại: {save_path}")


def plot_pr_curve(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_dir: Path,
    feature_names: np.ndarray,
) -> None:
    plt.figure(figsize=(8, 6))
    for name, model in models_dict.items():
        model_X_test = X_test
        if name == "LightGBM (Explainable Features)":
            model_X_test = X_test[:, np.isin(feature_names, EXPLAINABLE_FEATURES)]
        y_prob = model.predict_proba(model_X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap_score = average_precision_score(y_test, y_prob)
        plt.plot(recall, precision, label=f"{name} (AP = {ap_score:.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("LightGBM Precision-Recall Curve", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)

    save_path = save_dir / PR_CURVE_FILE
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu biểu đồ tại: {save_path}")


def main() -> None:
    print("Đang load dữ liệu test và các mô hình...")
    X_test, y_test, models, thresholds, feature_names = load_test_and_models()
    if not models:
        print("Không tìm thấy file model nào trong thư mục models/. Hãy chạy src/models.py trước.")
        return

    threshold_config = json.loads(
        (MODELS_DIR / ALERT_THRESHOLDS_FILE).read_text(encoding="utf-8")
    )
    review_capacity_per_day = int(threshold_config["review_capacity_per_day"])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for name, model in models.items():
        threshold = float(thresholds[name])
        model_X_test = X_test
        if name == "LightGBM (Explainable Features)":
            model_X_test = X_test[:, np.isin(feature_names, EXPLAINABLE_FEATURES)]
        summary_rows.append(
            evaluate_model(
                name,
                model,
                model_X_test,
                y_test,
                threshold,
                review_capacity_per_day,
            )
        )
        plot_confusion_matrix(name, model, model_X_test, y_test, threshold, FIGURES_DIR)

    plot_roc_curve(models, X_test, y_test, FIGURES_DIR, feature_names)
    plot_pr_curve(models, X_test, y_test, FIGURES_DIR, feature_names)

    df_comparison = pd.DataFrame(summary_rows)
    print("\n" + "=" * 55)
    print("BẢNG SO SÁNH TỔNG HỢP (TẬP TEST)")
    print("=" * 55)
    print(df_comparison.to_string(index=False))

    table_path = TABLES_DIR / METRICS_FILE
    df_comparison.to_csv(table_path, index=False)
    print(f"\nĐã lưu bảng so sánh tại: {table_path}")


if __name__ == "__main__":
    main()