"""Tính chỉ số và lưu biểu đồ."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from lightgbm import plot_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             average_precision_score, f1_score,
                             precision_score, recall_score)

COLORS = {0: "#2b5c8f", 1: "#d9534f"}
NAMES = {0: "Bình thường", 1: "Gian lận"}


def evaluate(model, X, y, threshold):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "average_precision": average_precision_score(y, prob),
    }


def _save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close("all")


def save_eda_plots(df, corr, out_dir):
    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, y, title in [(axes[0], df["Amount"], "Amount"),
                         (axes[1], np.log1p(df["Amount"]), "log(Amount + 1)")]:
        sns.boxplot(x=df["Class"], y=y, hue=df["Class"], palette=COLORS,
                    legend=False, ax=ax)
        ax.set_title(title)
    _save(out_dir / "amount.png")

    for name, x, bins in [("hour", df["Hour"], 24), ("hour48", df["Time"] // 3600, 48)]:
        _, axes = plt.subplots(1, 2, figsize=(13, 4))
        for c in [0, 1]:
            axes[0].hist(x[df["Class"] == c], bins=bins, range=(0, bins), density=True,
                         histtype="step", color=COLORS[c], label=NAMES[c])
        axes[0].set_title("Phân bố giao dịch theo giờ trong từng nhóm")
        axes[0].legend()
        rate = df.groupby(x.astype(int))["Class"].mean() * 100
        axes[1].bar(rate.index, rate.values, color=COLORS[1])
        axes[1].set_title("Tỷ lệ gian lận (%) theo giờ")
        _save(out_dir / f"{name}.png")

    plot = corr["Tương quan"].sort_values()
    plt.figure(figsize=(8, 7))
    plt.barh(plot.index, plot, color=[COLORS[int(v > 0)] for v in plot])
    plt.title("Tương quan Pearson với Class")
    _save(out_dir / "correlation.png")

    cols = list(dict.fromkeys(corr.index[:10].tolist() + ["Amount", "Time", "Class"]))
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, square=True)
    _save(out_dir / "heatmap.png")

    top = [c for c in corr.index if c.startswith("V")][:8]
    _, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.flat, top):
        groups = [df.loc[df["Class"] == c, col] for c in [0, 1]]
        for c, values in enumerate(groups):
            sns.kdeplot(values, ax=ax, color=COLORS[c], fill=True, alpha=0.25,
                        label=NAMES[c], warn_singular=False)
        ax.set_xlim(min(g.quantile(0.01) for g in groups),
                    max(g.quantile(0.99) for g in groups))
        ax.set_title(col)
    axes[0, 0].legend()
    _save(out_dir / "top_v.png")


def _confusion(model, X, y, threshold, path):
    pred = (model.predict_proba(X)[:, 1] >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["Normal", "Fraud"], cmap="Blues", values_format="d")
    _save(path)


def save_model_plots(baseline, model, X_val, y_val, X_test, y_test, threshold, out_dir):
    _confusion(baseline, X_val, y_val, 0.5, out_dir / "cm_baseline.png")
    _confusion(model, X_val, y_val, threshold, out_dir / "cm_val.png")
    _confusion(model, X_test, y_test, threshold, out_dir / "cm_test.png")

    history = baseline.evals_result_
    plt.figure(figsize=(9, 4))
    for name in ["training", "validation"]:
        plt.plot(history[name]["average_precision"], label=name)
    plt.xlabel("Boosting round")
    plt.ylabel("AUCPR")
    plt.legend()
    _save(out_dir / "learning_curve.png")

    ax = plt.figure(figsize=(8, 5)).gca()
    for name, X, y in [("Validation", X_val, y_val), ("Test", X_test, y_test)]:
        PrecisionRecallDisplay.from_predictions(
            y, model.predict_proba(X)[:, 1], name=name, ax=ax)
    _save(out_dir / "precision_recall.png")

    plot_importance(model, max_num_features=10, importance_type="gain", precision=0)
    _save(out_dir / "importance.png")
