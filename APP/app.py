"""Ứng dụng demo Phát hiện gian lận giao dịch PaySim (Streamlit).

Đồng bộ với các module trong src/:
  - src.config         : đường dẫn dữ liệu, mô hình, kết quả
  - src.preprocessing  : build_feature_dataframe (lọc TRANSFER/CASH_OUT, tạo đặc trưng),
                         preprocessor đã lưu (scale amount, hour_of_day)
  - src.models         : 4 mô hình đã train (XGBoost/LightGBM x Class Weight/RUS)
  - src.evaluation     : MODEL_FILES, bảng model_comparison.csv và các biểu đồ

Chạy:  streamlit run App/app.py   
"""
import sys
from pathlib import Path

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
from src.evaluation import MODEL_FILES  # noqa: E402
from src.preprocessing import ALLOWED_TYPES, build_feature_dataframe  # noqa: E402

st.set_page_config(page_title="PaySim Fraud Detection", page_icon="🛡️", layout="wide")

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
        transition: background 150ms ease, transform 180ms ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.1);
        transform: translateX(8px);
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

    .paysim-hero {
        background: linear-gradient(120deg, #10243d 0%, #174c77 68%, #167a78 100%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 22px;
        box-shadow: 0 14px 32px rgba(20, 45, 72, 0.16);
        color: #ffffff;
        margin: 0.15rem 0 1.5rem;
        padding: 1.8rem 2rem;
    }

    .paysim-hero .eyebrow {
        color: #b7d9f4;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
    }

    .paysim-hero h1 {
        color: #ffffff;
        font-size: clamp(1.8rem, 3.2vw, 2.6rem) !important;
        line-height: 1.18;
        margin: 0 0 0.65rem;
    }

    .paysim-hero p {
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

        .paysim-hero {
            border-radius: 16px;
            padding: 1.35rem;
        }

    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Giá trị mặc định / ví dụ cho form dự đoán
DEFAULT_INPUT = {
    "in_step": 12,
    "in_type": "CASH_OUT",
    "in_amount": 5000.0,
    "in_old_org": 20000.0,
    "in_new_org": 15000.0,
    "in_old_dest": 100000.0,
    "in_new_dest": 105000.0,
}
EXAMPLES = {
    "normal": DEFAULT_INPUT,
    # Mô thức hay gặp ở gian lận PaySim: rút sạch tài khoản gốc, tài khoản đích không ghi nhận số dư
    "suspicious": {
        "in_step": 3,
        "in_type": "TRANSFER",
        "in_amount": 250000.0,
        "in_old_org": 250000.0,
        "in_new_org": 0.0,
        "in_old_dest": 0.0,
        "in_new_dest": 0.0,
    },
}


def set_example(name: str) -> None:
    st.session_state.update(EXAMPLES[name])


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


@st.cache_data(show_spinner=False)
def compute_eda_summary():
    """Đọc 4 cột của file raw và tính sẵn các bảng tổng hợp nhỏ (tránh giữ 6 triệu dòng trong RAM)."""
    path = RAW_DATA_DIR / DEFAULT_RAW_FILE
    if not path.exists():
        return None

    df = pd.read_csv(
        path,
        usecols=["step", "type", "amount", "isFraud"],
        dtype={"step": "int16", "type": "category", "amount": "float32", "isFraud": "int8"},
    )

    by_type = df.groupby("type", observed=True)["isFraud"].agg(total="size", fraud="sum").reset_index()
    by_type["type"] = by_type["type"].astype(str)
    by_type["fraud_rate_pct"] = by_type["fraud"] / by_type["total"] * 100

    sub = df[df["type"].isin(ALLOWED_TYPES)]
    # Cùng cách tính mốc cắt với src.preprocessing.split_by_time
    steps_sorted = np.sort(sub["step"].to_numpy())
    cut_step = int(steps_sorted[int(len(sub) * 0.8)])

    hour = sub["step"].astype("int32") % 24
    by_hour = sub.assign(hour=hour).groupby("hour")["isFraud"].agg(total="size", fraud="sum").reset_index()
    by_hour["fraud_rate_pct"] = by_hour["fraud"] / by_hour["total"] * 100

    all_steps = range(int(df["step"].min()), int(df["step"].max()) + 1)
    fraud_by_step = sub[sub["isFraud"] == 1].groupby("step").size().reindex(all_steps, fill_value=0)

    fraud_rows = sub[sub["isFraud"] == 1]
    legit_rows = sub[sub["isFraud"] == 0]
    amount_sample = pd.concat([fraud_rows, legit_rows.sample(n=min(50_000, len(legit_rows)), random_state=42)])

    return {
        "n_total": int(len(df)),
        "n_fraud": int(df["isFraud"].sum()),
        "n_filtered": int(len(sub)),
        "n_filtered_fraud": int(sub["isFraud"].sum()),
        "cut_step": cut_step,
        "by_type": by_type,
        "by_hour": by_hour,
        "fraud_by_step": fraud_by_step,
        "amount_sample": amount_sample[["amount", "isFraud"]].reset_index(drop=True),
    }


# ==========================================
# 2. TẠO ĐẶC TRƯNG CHO DỰ ĐOÁN
# ==========================================
def make_feature_row(step, trans_type, amount, old_org, new_org, old_dest, new_dest) -> pd.DataFrame:
    """Tạo 1 dòng đặc trưng bằng chính hàm của src.preprocessing (tránh lệch với lúc train).

    Kết quả có đúng các cột như X_train trước khi qua preprocessor:
    type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
    errorBalanceOrig, errorBalanceDest, hour_of_day
    """
    raw = pd.DataFrame([{
        "step": step,
        "type": trans_type,
        "amount": amount,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
    }])
    feats = build_feature_dataframe(raw)
    return feats[[c for c in feats.columns if c not in ("isFraud", "step")]]


def predict_all(models: dict, preprocessor, features: pd.DataFrame) -> dict:
    X = preprocessor.transform(features)
    return {name: float(model.predict_proba(X)[0, 1]) for name, model in models.items()}


# ==========================================
# 3. CÁC TRANG GIAO DIỆN
# ==========================================
def page_intro():
    st.markdown(
        """
        <section class="paysim-hero">
            <div class="eyebrow">PaySim · Fraud Analytics</div>
            <h1>Phát hiện gian lận giao dịch</h1>
            <p>
                Khám phá dữ liệu, đánh giá mô hình và dự đoán rủi ro giao dịch
                trên bộ dữ liệu mô phỏng PaySim.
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
        c3.metric("Sau lọc TRANSFER + CASH_OUT", f"{summary['n_filtered']:,}")
        c4.metric(
            "Gian lận sau lọc",
            f"{summary['n_filtered_fraud']:,}",
            f"{summary['n_filtered_fraud'] / summary['n_filtered']:.3%}",
            delta_color="off",
        )
    else:
        st.warning(f"Không tìm thấy file dữ liệu: {RAW_DATA_DIR / DEFAULT_RAW_FILE}")

    with st.expander("Tìm hiểu quy trình xử lý dữ liệu", expanded=False):
        st.markdown(
            f"""
            1. **Lọc giao dịch:** chỉ giữ {', '.join(ALLOWED_TYPES)} (gian lận chỉ xuất hiện ở hai loại này).
            2. **Đặc trưng:** `errorBalanceOrig`, `errorBalanceDest` (sai số số dư) và `hour_of_day = step % 24`;
               bỏ các cột định danh và `isFlaggedFraud`.
            3. **Chia Train/Test theo thời gian:** 80% step đầu để train, phần còn lại để test nhằm tránh rò rỉ dữ liệu tương lai.
            4. **Xử lý mất cân bằng:** Class Weight hoặc Random Undersampling (RUS, tỷ lệ gian lận : bình thường = 1 : 10).
            5. **Mô hình:** XGBoost và LightGBM, tổng cộng 4 cấu hình.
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
        st.warning(f"Không tìm thấy dữ liệu. Hãy đặt file CSV tại: {RAW_DATA_DIR / DEFAULT_RAW_FILE}")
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
        st.caption(
            "Gian lận chỉ xuất hiện ở TRANSFER và CASH_OUT, nên pipeline chỉ giữ hai loại này "
            "(bỏ PAYMENT, CASH_IN, DEBIT)."
        )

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
        st.caption("Mẫu gồm toàn bộ giao dịch gian lận và 50.000 giao dịch bình thường lấy ngẫu nhiên (để vẽ nhanh).")

    with tab_hour:
        by_hour = summary["by_hour"].set_index("hour")["fraud_rate_pct"].rename("Tỷ lệ gian lận (%)")
        st.bar_chart(by_hour)

    with tab_time:
        fraud_by_step = summary["fraud_by_step"]
        fig2, ax2 = plt.subplots(figsize=(10, 3.5))
        ax2.plot(fraud_by_step.index, fraud_by_step.values, color=COLOR_FRAUD, linewidth=1)
        ax2.axvline(summary["cut_step"], color="black", linestyle="--", label=f"Mốc cắt Train/Test (step {summary['cut_step']})")
        ax2.set_xlabel("step (1 step = 1 giờ)")
        ax2.set_ylabel("Số ca gian lận")
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption("Chia theo thời gian: các step trước mốc dùng để huấn luyện, các step sau mốc dùng để kiểm tra.")


def page_inference():
    st.title("🤖 Dự Đoán Giao Dịch (Inference)")

    models, errors = load_models()
    preprocessor, prep_error = load_preprocessor()

    if prep_error:
        st.error(prep_error)
    for label, message in errors.items():
        st.warning(f"{label}: {message}. Hãy chạy src/models.py để train mô hình.")
    if not models or preprocessor is None:
        return

    for key, value in DEFAULT_INPUT.items():
        st.session_state.setdefault(key, value)

    st.markdown("Nhập thông số một giao dịch (hoặc chọn ví dụ nhanh) để 4 mô hình cùng dự đoán.")
    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Mẫu: Bình thường", on_click=set_example, args=("normal",))
    b2.button("Mẫu: Đáng ngờ", on_click=set_example, args=("suspicious",))

    with st.form("inference_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Thông tin giao dịch**")
            step = st.number_input("Step (thời gian, 1 step = 1 giờ)", min_value=1, max_value=743, step=1, key="in_step")
            trans_type = st.selectbox("Loại giao dịch (Type)", ALLOWED_TYPES, key="in_type")
            amount = st.number_input("Số tiền giao dịch (Amount)", min_value=0.0, step=1000.0, key="in_amount")
        with col2:
            st.markdown("**Số dư tài khoản**")
            old_org = st.number_input("Số dư người gửi trước GD (oldbalanceOrg)", min_value=0.0, step=1000.0, key="in_old_org")
            new_org = st.number_input("Số dư người gửi sau GD (newbalanceOrig)", min_value=0.0, step=1000.0, key="in_new_org")
            old_dest = st.number_input("Số dư người nhận trước GD (oldbalanceDest)", min_value=0.0, step=1000.0, key="in_old_dest")
            new_dest = st.number_input("Số dư người nhận sau GD (newbalanceDest)", min_value=0.0, step=1000.0, key="in_new_dest")

        c_a, c_b = st.columns(2)
        main_model = c_a.selectbox("Mô hình chính", list(models.keys()))
        threshold = c_b.slider("Ngưỡng cảnh báo gian lận", 0.05, 0.95, 0.50, 0.05)
        submitted = st.form_submit_button("Dự đoán")

    if not submitted:
        return

    features = make_feature_row(step, trans_type, amount, old_org, new_org, old_dest, new_dest)

    st.markdown("**Đặc trưng đưa vào mô hình** (trước khi scale):")
    st.dataframe(features, hide_index=True)
    st.caption(
        f"`hour_of_day` = step % 24 = {int(step) % 24}. "
        "Mô hình không dùng trực tiếp `step`; số tiền và giờ được scale bằng preprocessor đã lưu."
    )

    try:
        probabilities = predict_all(models, preprocessor, features)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Lỗi dự đoán: {exc}. Kiểm tra mô hình và preprocessor có cùng phiên bản (cùng lần chạy) không.")
        return

    st.markdown("---")
    st.subheader("Kết quả dự đoán")
    prob_main = probabilities[main_model]
    if prob_main >= threshold:
        st.error(f"🚨 **CẢNH BÁO: NGHI GIAN LẬN** theo {main_model} (xác suất: {prob_main:.2%})")
    else:
        st.success(f"✅ **KHÔNG CẢNH BÁO** theo {main_model} (xác suất gian lận: {prob_main:.2%})")
    st.progress(prob_main, text=f"{main_model} · xác suất gian lận {prob_main:.1%}")

    result = pd.DataFrame({
        "Mô hình": list(probabilities.keys()),
        "Xác suất gian lận": [f"{p:.2%}" for p in probabilities.values()],
        "Kết luận": ["Nghi gian lận" if p >= threshold else "Bình thường" for p in probabilities.values()],
    })
    st.dataframe(result, hide_index=True)
    st.caption(
        "Các mô hình huấn luyện bằng RUS thường cho xác suất cao hơn mô hình Class Weight "
        "(vì tập train đã bị giảm lớp bình thường), nên cùng một ngưỡng có thể cho kết luận khác nhau."
    )


def page_model_evaluation():
    st.title("📈 Đánh Giá Mô Hình")
    st.markdown(
        "Kết quả trên **tập Test** (các step sau mốc cắt thời gian), đọc từ file do `src/evaluation.py` tạo ra. "
        "Cột *Lớp 1* là lớp gian lận."
    )

    table_path = TABLES_DIR / "model_comparison.csv"
    if not table_path.exists():
        st.info(f"Chưa có {table_path}. Hãy chạy `python -m src.evaluation` để tạo bảng và biểu đồ.")
        return

    df = pd.read_csv(table_path)
    tab_table, tab_curves, tab_cm = st.tabs(["Bảng so sánh", "ROC và PR", "Confusion Matrix"])

    with tab_table:
        st.dataframe(df, hide_index=True)
        if "PR-AUC" in df.columns:
            best = df.loc[df["PR-AUC"].idxmax()]
            st.success(f"PR-AUC cao nhất: **{best['Mô hình']}** ({best['PR-AUC']:.4f}).")
        metric_cols = [c for c in ("Precision (Lớp 1)", "Recall (Lớp 1)", "F1-Score (Lớp 1)", "PR-AUC") if c in df.columns]
        if metric_cols:
            st.bar_chart(df.set_index("Mô hình")[metric_cols])
        st.caption(
            "Nên đọc Precision và Recall cùng nhau: Recall cao nghĩa là bắt được nhiều gian lận, "
            "Precision thấp nghĩa là nhiều cảnh báo nhầm."
        )

    with tab_curves:
        shown = False
        for filename, title in (("roc_curve_comparison.png", "ROC Curve"), ("pr_curve_comparison.png", "Precision-Recall Curve")):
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
        path = FIGURES_DIR / f"confusion_matrix_{safe_name}.png"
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
