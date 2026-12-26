"""IEEE-CIS fraud detection dashboard.

Đồng bộ với các module trong src/:
  - src.config         : đường dẫn dữ liệu, mô hình, kết quả
  - src.preprocessing  : hợp nhất IEEE-CIS và tạo đặc trưng
  - src.models         : huấn luyện hai mô hình LightGBM và hiệu chỉnh ngưỡng cảnh báo
  - src.evaluation     : bảng chỉ số và biểu đồ đánh giá

Chạy:  streamlit run app.py   
"""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def _find_project_root() -> Path:
    """Đi ngược lên cho đến khi gặp thư mục chứa src/."""
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "src").is_dir():
            return candidate
    return here.parent.parent


PROJECT_ROOT = _find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_RAW_FILE,
    FIGURES_DIR,
    MODELS_DIR,
    PREPROCESSOR_FILE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.evaluation import (  # noqa: E402
    CONFUSION_MATRIX_PREFIX,
    METRICS_FILE,
    MODEL_FILES,
    PR_CURVE_FILE,
    ROC_CURVE_FILE,
)
from src.models import ALERT_THRESHOLDS_FILE, EXPLAINABLE_FEATURES  # noqa: E402
from src.preprocessing import (  # noqa: E402
    TRAIN_RATIO,
    VALIDATION_RATIO,
    prepare_inference_features,
)

st.set_page_config(page_title="IEEE-CIS Fraud Detection", page_icon="🛡️", layout="wide")

COLOR_NORMAL = "#2b5c8f"
COLOR_FRAUD = "#d9534f"

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
        color: #17243a;
    }

    .block-container {
        max-width: 1240px;
        padding: 5.5rem 2rem 3rem;
    }

    h1, h2, h3 {
        color: #14243b;
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: 2.15rem !important;
        font-weight: 750 !important;
    }

    [data-testid="stMarkdownContainer"] p {
        line-height: 1.65;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243d 0%, #173b60 100%);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #edf4ff !important;
    }

    [data-testid="stSidebar"] h1 {
        font-size: 1.55rem !important;
        margin-bottom: 1.1rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 10px;
        padding: 0.45rem 0.65rem;
        transition: background 150ms ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.1);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #2563a6;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e4eaf2;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(27, 49, 77, 0.06);
        padding: 1rem 1.1rem;
    }

    [data-testid="stMetricLabel"] p {
        color: #607087;
        font-size: 0.92rem;
    }

    [data-testid="stMetricValue"] {
        color: #14243b;
        font-size: clamp(1.5rem, 3vw, 2.2rem);
    }

    [data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid #e4eaf2;
        border-radius: 18px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 5px 18px rgba(27, 49, 77, 0.05);
    }

    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        border-radius: 10px;
        font-weight: 650;
        transition: transform 120ms ease, box-shadow 120ms ease;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(37, 99, 166, 0.16);
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
    }

    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 9px 9px 0 0;
        font-weight: 600;
    }

    .fraud-hero {
        background: linear-gradient(120deg, #10243d 0%, #174c77 68%, #167a78 100%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 22px;
        box-shadow: 0 14px 32px rgba(20, 45, 72, 0.16);
        color: #ffffff;
        margin: 0.15rem 0 1.5rem;
        padding: 1.8rem 2rem;
    }

    .fraud-hero .eyebrow {
        color: #b7d9f4;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
    }

    .fraud-hero h1 {
        color: #ffffff;
        font-size: clamp(1.8rem, 3.2vw, 2.6rem) !important;
        line-height: 1.18;
        margin: 0 0 0.65rem;
    }

    .fraud-hero p {
        color: #e2edf8;
        font-size: 1.02rem;
        margin: 0;
        max-width: 760px;
    }

    @media (max-width: 700px) {
        .block-container {
            padding: 5rem 1rem 2rem;
        }

        h1 {
            font-size: 1.75rem !important;
        }

        .fraud-hero {
            border-radius: 16px;
            padding: 1.35rem;
        }

    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 1. LOAD MÔ HÌNH, PREPROCESSOR, DỮ LIỆU EDA
# ==========================================
@st.cache_resource
def load_models():
    """Load các mô hình có trong models/ (theo MODEL_FILES của src.evaluation)."""
    models, errors = {}, {}
    for label, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if not path.exists():
            errors[label] = f"Không thấy file {path.name}"
            continue
        try:
            models[label] = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            errors[label] = f"Lỗi load {path.name}: {exc}"
    return models, errors


@st.cache_resource
def load_preprocessor():
    path = PROCESSED_DATA_DIR / PREPROCESSOR_FILE
    if not path.exists():
        return None, f"Không thấy {path}. Hãy chạy src/preprocessing.py trước."
    try:
        return joblib.load(path), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Lỗi load preprocessor: {exc}"


@st.cache_data
def load_alert_thresholds():
    path = MODELS_DIR / ALERT_THRESHOLDS_FILE
    if not path.exists():
        return None, f"Không thấy {path}. Hãy chạy src/models.py để chọn ngưỡng từ tập validation."
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Không thể đọc cấu hình ngưỡng cảnh báo: {exc}"


@st.cache_data(show_spinner=False)
def compute_eda_summary():
    """Read only summary columns so the raw dataset is not retained in app memory."""
    path = RAW_DATA_DIR / DEFAULT_RAW_FILE
    if not path.exists():
        return None

    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            with archive.open("train_transaction.csv") as transaction_file:
                df = pd.read_csv(
                    transaction_file,
                    usecols=["TransactionDT", "ProductCD", "TransactionAmt", "isFraud"],
                    dtype={"TransactionDT": "int32", "ProductCD": "category", "TransactionAmt": "float32", "isFraud": "int8"},
                )
    else:
        df = pd.read_csv(
            path,
            usecols=["TransactionDT", "ProductCD", "TransactionAmt", "isFraud"],
            dtype={"TransactionDT": "int32", "ProductCD": "category", "TransactionAmt": "float32", "isFraud": "int8"},
        )

    df["step"] = df["TransactionDT"] // 86_400
    df["type"] = df["ProductCD"]
    df["amount"] = df["TransactionAmt"]

    by_type = df.groupby("type", observed=True)["isFraud"].agg(total="size", fraud="sum").reset_index()
    by_type["type"] = by_type["type"].astype(str)
    by_type["fraud_rate_pct"] = by_type["fraud"] / by_type["total"] * 100

    sorted_times = np.sort(df["TransactionDT"].to_numpy())
    cut_steps = [
        int(sorted_times[int(len(sorted_times) * ratio)]) // 86_400
        for ratio in (TRAIN_RATIO, TRAIN_RATIO + VALIDATION_RATIO)
    ]

    hour = (df["TransactionDT"] % 86_400) // 3_600
    by_hour = df.assign(hour=hour).groupby("hour")["isFraud"].agg(total="size", fraud="sum").reset_index()
    by_hour["fraud_rate_pct"] = by_hour["fraud"] / by_hour["total"] * 100

    all_steps = range(int(df["step"].min()), int(df["step"].max()) + 1)
    fraud_by_step = df[df["isFraud"] == 1].groupby("step").size().reindex(all_steps, fill_value=0)

    fraud_rows = df[df["isFraud"] == 1]
    legit_rows = df[df["isFraud"] == 0]
    amount_sample = pd.concat([fraud_rows, legit_rows.sample(n=min(50_000, len(legit_rows)), random_state=42)])

    return {
        "n_total": int(len(df)),
        "n_fraud": int(df["isFraud"].sum()),
        "cut_steps": cut_steps,
        "by_type": by_type,
        "by_hour": by_hour,
        "fraud_by_step": fraud_by_step,
        "amount_sample": amount_sample[["amount", "isFraud"]].reset_index(drop=True),
    }


# ==========================================
# 2. BATCH PREDICTION
# ==========================================
def page_ieee_inference(models: dict, preprocessor, threshold_config: dict) -> None:
    st.title("🤖 Dự đoán giao dịch IEEE-CIS")
    st.markdown(
        "Tải lên file giao dịch IEEE-CIS (`test_transaction.csv` hoặc cùng định dạng). "
        "Có thể tải thêm file identity tương ứng để dùng các đặc trưng thiết bị. "
        "Ngưỡng gợi ý được chọn trên tập validation để không vượt quá "
        f"{threshold_config['review_capacity_per_day']} cảnh báo/ngày ở tập đó; "
        "số cảnh báo thực tế còn tùy thuộc dữ liệu tải lên."
    )
    main_model = st.selectbox("Mô hình", list(models.keys()))
    with st.form("ieee_inference_form"):
        transaction_file = st.file_uploader("Transaction CSV", type="csv", key="ieee_transactions")
        identity_file = st.file_uploader("Identity CSV (không bắt buộc)", type="csv", key="ieee_identity")
        default_threshold = float(threshold_config["thresholds"][main_model])
        threshold = st.number_input(
            "Ngưỡng cảnh báo gian lận",
            min_value=0.0,
            max_value=max(1.0, default_threshold),
            value=default_threshold,
            step=0.001,
        )
        submitted = st.form_submit_button("Chấm điểm giao dịch")

    if submitted:
        if transaction_file is None:
            st.error("Vui lòng tải lên file transaction CSV.")
        else:
            try:
                transactions = pd.read_csv(transaction_file, low_memory=False)
                identity = pd.read_csv(identity_file, low_memory=False) if identity_file is not None else None
                features, X = prepare_inference_features(transactions, identity, preprocessor)
                feature_names = preprocessor.get_feature_names_out().astype(str)
                explainable_indices = np.flatnonzero(np.isin(feature_names, EXPLAINABLE_FEATURES))
                probabilities = {
                    name: model.predict_proba(
                        X[:, explainable_indices]
                        if name == "LightGBM (Explainable Features)"
                        else X
                    )[:, 1]
                    for name, model in models.items()
                }
                results = pd.DataFrame(
                    {"TransactionID": transactions["TransactionID"].to_numpy()}
                )
                for name, values in probabilities.items():
                    results[f"{name} · P(fraud)"] = values
                results["Ngưỡng cảnh báo"] = threshold
                main_scores = probabilities[main_model]
                results["Kết luận"] = np.where(
                    main_scores >= threshold,
                    "Nghi gian lận",
                    "Bình thường",
                )

                explanation = None
                flagged_indices = np.flatnonzero(main_scores >= threshold)
                if flagged_indices.size:
                    selected_index = flagged_indices[np.argmax(main_scores[flagged_indices])]
                    selected_model = models[main_model]
                    selected_X = (
                        X[:, explainable_indices]
                        if main_model == "LightGBM (Explainable Features)"
                        else X
                    )
                    selected_feature_names = (
                        feature_names[explainable_indices]
                        if main_model == "LightGBM (Explainable Features)"
                        else feature_names
                    )
                    contributions = selected_model.predict(
                        selected_X[[selected_index]],
                        pred_contrib=True,
                    )[0, :-1]
                    important_indices = np.argsort(np.abs(contributions))[::-1][:10]
                    explanation = pd.DataFrame(
                        {
                            "Đặc trưng": selected_feature_names[important_indices],
                            "Giá trị": features.iloc[selected_index]
                            .reindex(selected_feature_names[important_indices])
                            .to_numpy(),
                            "Đóng góp log-odds": contributions[important_indices],
                            "Tác động": np.where(
                                contributions[important_indices] >= 0,
                                "Tăng rủi ro",
                                "Giảm rủi ro",
                            ),
                        }
                    )
                st.session_state["ieee_cis_prediction"] = {
                    "results": results,
                    "explanation": explanation,
                    "model": main_model,
                    "threshold": threshold,
                    "actual": transactions["isFraud"].to_numpy() if "isFraud" in transactions else None,
                }
            except Exception as exc:  # noqa: BLE001
                st.error(f"Không thể xử lý dữ liệu IEEE-CIS: {exc}")
                return

    prediction = st.session_state.get("ieee_cis_prediction")
    if prediction is None:
        return
    results = prediction["results"]
    explanation = prediction["explanation"]
    st.metric("Số giao dịch đã chấm điểm", f"{len(results):,}")
    st.metric("Số cảnh báo", f"{int((results['Kết luận'] == 'Nghi gian lận').sum()):,}")
    st.caption(
        f"Mô hình: {prediction['model']} · Ngưỡng đã dùng: {prediction['threshold']:.6f}"
    )
    actual = prediction.get("actual")
    if actual is not None:
        flagged = (results["Kết luận"] == "Nghi gian lận").to_numpy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Gian lận bắt được", f"{int((flagged & (actual == 1)).sum()):,}")
        c2.metric("Gian lận bỏ sót", f"{int((~flagged & (actual == 1)).sum()):,}")
        c3.metric("Cảnh báo nhầm", f"{int((flagged & (actual == 0)).sum()):,}")
    st.dataframe(results.head(1_000), hide_index=True)
    if explanation is not None:
        st.markdown("**Các đặc trưng đóng góp nhiều nhất vào điểm số**")
        st.caption(
            "Giải thích giao dịch bị gắn cờ có xác suất cao nhất. Đóng góp log-odds mô tả ảnh hưởng "
            "của từng đặc trưng lên điểm LightGBM, không chứng minh quan hệ nhân quả."
        )
        st.dataframe(explanation, hide_index=True)
    st.download_button(
        "Tải kết quả CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name="ieee_cis_predictions.csv",
        mime="text/csv",
    )


# ==========================================
# 3. CÁC TRANG GIAO DIỆN
# ==========================================
def page_intro():
    st.markdown(
        """
        <section class="fraud-hero">
            <div class="eyebrow">IEEE-CIS · Fraud Analytics</div>
            <h1>Phát hiện gian lận giao dịch</h1>
            <p>
                Khám phá dữ liệu, đánh giá mô hình và dự đoán rủi ro giao dịch
                trên bộ dữ liệu IEEE-CIS.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    summary = compute_eda_summary()
    if summary is not None:
        c1, c2 = st.columns(2)
        c1.metric("Tổng giao dịch (raw)", f"{summary['n_total']:,}")
        c2.metric(
            "Gian lận (raw)",
            f"{summary['n_fraud']:,}",
            f"{summary['n_fraud'] / summary['n_total']:.3%} tỷ lệ",
            delta_color="off",
        )
        c3, c4 = st.columns(2)
        c3.metric("Nhóm sản phẩm", f"{len(summary['by_type']):,}")
        c4.metric("Tập dữ liệu", "IEEE-CIS train")
    else:
        st.warning(f"Không tìm thấy file dữ liệu: {RAW_DATA_DIR / DEFAULT_RAW_FILE}")

    with st.expander("Tìm hiểu quy trình xử lý dữ liệu", expanded=False):
        st.markdown(
            """
            1. **Kết hợp dữ liệu:** ghép `train_transaction.csv` với `train_identity.csv` theo `TransactionID`.
            2. **Đặc trưng:** thuộc tính giao dịch/thiết bị, ngày và giờ tương đối, lịch sử `card1`
               (chỉ tính từ giao dịch trước đó). Biến phân loại được mã hóa, giá trị số bị thiếu để LightGBM tự xử lý.
            3. **Chia theo thời gian:** 60% train, 20% validation, 20% test theo `TransactionDT`.
            4. **Mô hình:** hai LightGBM (đầy đủ đặc trưng và dễ giải thích), dừng sớm trên validation.
               Ngưỡng cảnh báo cũng được chọn trên validation.
            """
        )
    st.info(
        "Vì dữ liệu gian lận cực hiếm, **accuracy không có ý nghĩa**. "
        "Hãy đọc kết quả qua Precision, Recall (lớp gian lận) và PR-AUC."
    )


def page_data_visualization():
    st.title("📊 Khám Phá Dữ Liệu (EDA)")

    summary = compute_eda_summary()
    if summary is None:
        st.warning(f"Không tìm thấy dữ liệu IEEE-CIS tại: {RAW_DATA_DIR / DEFAULT_RAW_FILE}")
        return

    tab_type, tab_amount, tab_hour, tab_time = st.tabs(
        ["Loại giao dịch", "Số tiền", "Theo giờ", "Theo thời gian"]
    )

    with tab_type:
        by_type = summary["by_type"].rename(
            columns={"type": "Loại", "total": "Số giao dịch", "fraud": "Số gian lận", "fraud_rate_pct": "Tỷ lệ gian lận (%)"}
        )
        left, right = st.columns([3, 2])
        left.dataframe(by_type, hide_index=True)
        right.bar_chart(by_type.set_index("Loại")["Số gian lận"])
        st.caption("ProductCD thể hiện nhóm sản phẩm trong IEEE-CIS.")

    with tab_amount:
        sample = summary["amount_sample"]
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        groups = [np.log1p(sample.loc[sample["isFraud"] == k, "amount"]) for k in (0, 1)]
        box = ax1.boxplot(groups, patch_artist=True)
        ax1.set_xticks([1, 2])
        ax1.set_xticklabels(["Bình thường (0)", "Gian lận (1)"])
        for patch, color in zip(box["boxes"], (COLOR_NORMAL, COLOR_FRAUD)):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax1.set_ylabel("log(Amount + 1)")
        st.pyplot(fig1)
        plt.close(fig1)
        st.caption("Mẫu gồm toàn bộ giao dịch gian lận và tối đa 50.000 giao dịch bình thường lấy ngẫu nhiên.")

    with tab_hour:
        by_hour = summary["by_hour"].set_index("hour")["fraud_rate_pct"].rename("Tỷ lệ gian lận (%)")
        st.bar_chart(by_hour)

    with tab_time:
        fraud_by_step = summary["fraud_by_step"]
        fig2, ax2 = plt.subplots(figsize=(10, 3.5))
        ax2.plot(fraud_by_step.index, fraud_by_step.values, color=COLOR_FRAUD, linewidth=1)
        for step, label, style in zip(summary["cut_steps"], ("Train/Validation", "Validation/Test"), ("--", ":")):
            ax2.axvline(step, color="black", linestyle=style, label=f"Mốc {label} (ngày {step})")
        ax2.set_xlabel("Ngày tương đối (TransactionDT // 86.400)")
        ax2.set_ylabel("Số ca gian lận")
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption(
            "Trục thời gian là ngày tương đối trong IEEE-CIS; hai đường dọc là mốc chia train/validation/test."
        )


def page_inference():
    models, errors = load_models()
    preprocessor, prep_error = load_preprocessor()
    threshold_config, threshold_error = load_alert_thresholds()

    for label, message in errors.items():
        st.warning(f"{label}: {message}. Hãy chạy src/models.py để train mô hình.")
    if prep_error:
        st.error(prep_error)
    if threshold_error:
        st.error(threshold_error)
    if models and preprocessor is not None and threshold_config is not None:
        page_ieee_inference(models, preprocessor, threshold_config)


def page_model_evaluation():
    st.title("📈 Đánh Giá LightGBM")
    st.markdown(
        "Kết quả trên **tập Test** (các giao dịch sau mốc `TransactionDT`), đọc từ file do `src/evaluation.py` tạo ra. "
        "Cột *Lớp 1* là lớp gian lận. Ngưỡng cảnh báo được chọn trên validation, không tối ưu trên tập Test."
    )

    table_path = TABLES_DIR / METRICS_FILE
    if not table_path.exists():
        st.info(f"Chưa có {table_path}. Hãy chạy `python -m src.evaluation` để tạo bảng và biểu đồ.")
        return

    df = pd.read_csv(table_path)
    tab_table, tab_curves, tab_cm = st.tabs(["Chỉ số LightGBM", "ROC và PR", "Confusion Matrix"])

    with tab_table:
        st.dataframe(df, hide_index=True)
        if "PR-AUC" in df.columns:
            best = df.loc[df["PR-AUC"].idxmax()]
            st.success(f"PR-AUC của **{best['Mô hình']}**: {best['PR-AUC']:.4f}.")
        metric_cols = [c for c in ("Precision (Lớp 1)", "Recall (Lớp 1)", "F1-Score (Lớp 1)", "PR-AUC") if c in df.columns]
        if metric_cols:
            st.bar_chart(df.set_index("Mô hình")[metric_cols])
        st.caption(
            "Nên đọc Precision và Recall cùng nhau: Recall cao nghĩa là bắt được nhiều gian lận, "
            "Precision thấp nghĩa là nhiều cảnh báo nhầm."
        )

    with tab_curves:
        shown = False
        for filename, title in ((ROC_CURVE_FILE, "ROC Curve"), (PR_CURVE_FILE, "Precision-Recall Curve")):
            path = FIGURES_DIR / filename
            if path.exists():
                st.markdown(f"**{title}**")
                st.image(str(path))
                shown = True
        if not shown:
            st.info("Chưa có ảnh ROC/PR. Hãy chạy `python -m src.evaluation`.")

    with tab_cm:
        model_name = st.selectbox("Chọn mô hình", df["Mô hình"].tolist())
        # Cùng quy tắc đặt tên với src.evaluation.plot_confusion_matrix
        safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = FIGURES_DIR / f"{CONFUSION_MATRIX_PREFIX}_{safe_name}.png"
        if path.exists():
            st.image(str(path))
        else:
            st.info(f"Chưa có ảnh {path.name}.")


# ==========================================
# 4. ĐIỀU HƯỚNG CHÍNH (SIDEBAR)
# ==========================================
def main():
    st.sidebar.title("Menu Điều Hướng")
    pages = {
        "🏠 Giới thiệu": page_intro,
        "📊 Khám phá dữ liệu": page_data_visualization,
        "🤖 Dự đoán": page_inference,
        "📈 Đánh giá mô hình": page_model_evaluation,
    }
    selection = st.sidebar.radio("Chọn trang:", list(pages.keys()))
    pages[selection]()


if __name__ == "__main__":
    with st.spinner("Đang tải giao diện và dữ liệu, vui lòng chờ...", show_time=True):
        main()