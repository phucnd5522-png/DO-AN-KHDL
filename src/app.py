"""Giao diện: streamlit run src/app.py"""
import json

import pandas as pd
import streamlit as st

from main import MODEL_DIR, RESULT_DIR, main
from preprocessing import RAW_PATH, ROOT

st.set_page_config(page_title="Phát hiện gian lận thẻ tín dụng", layout="wide")
st.title("Phát hiện gian lận thẻ tín dụng bằng LightGBM")

# metrics.csv và các biểu đồ cuối được ghi sau cùng
if not (RESULT_DIR / "importance.png").exists():
    if not RAW_PATH.exists():
        st.error(f"Chưa có dữ liệu. Hãy đặt creditcard.csv vào {RAW_PATH} rồi tải lại trang.")
    elif st.button("Chạy phân tích và huấn luyện"):
        with st.spinner("Đang xử lý, có thể mất vài phút..."):
            main()
        st.rerun()
    else:
        st.info("Chưa có kết quả. Bấm nút để chạy toàn bộ quy trình.")
    st.stop()


def read(name):
    return pd.read_csv(RESULT_DIR / f"{name}.csv", index_col=0)


def show(data, **kw):
    st.dataframe(data, width="stretch", **kw)


def img(name, ratio=1.0):
    box = st.columns([ratio, 1 - ratio])[0] if ratio < 1 else st.container()
    box.image(str(RESULT_DIR / f"{name}.png"), width="stretch")


def section(title, source=None):
    st.divider()
    st.header(title, anchor=f"s{len(NAV)}")
    NAV.append(title)
    if source:
        with st.expander(f"Mã nguồn: {source}"):
            st.code((ROOT / "Src" / source).read_text(encoding="utf-8"), language="python")


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


NAV = []
o = json.loads((RESULT_DIR / "overview.json").read_text())
threshold = json.loads((MODEL_DIR / "threshold.json").read_text())["threshold"]
metrics = read("metrics")
test = metrics.loc["tuned_test"]
LABELS = [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"),
          ("Average Precision", "average_precision")]


def score_cards(row):
    cards([(label, f"{metrics.loc[row, key]:.3f}") for label, key in LABELS])


st.write("Kết quả trên tập Test, là các giao dịch xảy ra sau cùng.")
score_cards("tuned_test")

section("Tổng quan dữ liệu", "preprocessing.py")
cards([("Số dòng", f"{o['rows']:,}"), ("Số cột", o["cols"]),
       ("Gian lận", f"{o['fraud']} ({o['fraud'] / o['rows']:.2%})"), ("Giá trị thiếu", o["missing"])])
st.subheader("Amount theo từng lớp (0: bình thường, 1: gian lận)")
show(read("amount_stats"))

section("Làm sạch dữ liệu")
cards([("Dòng trong nhóm trùng", f"{o['dup_rows']:,}"), ("Dòng bị loại", f"{o['removed']:,}"),
       ("Gian lận bị loại", o["removed_fraud"]), ("Còn lại", f"{o['clean_rows']:,}")])
st.write(f"Gian lận chiếm {o['dup_fraud'] / max(o['dup_rows'], 1):.2%} số dòng trùng. Không có ID giao dịch "
         "để phân biệt lỗi ghi log với giao dịch lặp thật, nên bản trùng được loại để tránh rò rỉ dữ liệu.")

section("Số tiền và thời gian")
img("amount")
st.subheader("Theo giờ trong ngày")
img("hour")
st.subheader("Trong 48 giờ liên tục")
img("hour48")
show(read("day_stats"))
st.info("Số vụ nhiều chưa chắc tỷ lệ cao: giờ ít giao dịch chỉ cần vài vụ gian lận là tỷ lệ tăng vọt.")

section("Đặc trưng liên quan đến gian lận", "evaluate.py")
tabs = st.tabs(["Tương quan", "Heatmap", "Phân phối", "Độ lệch"])
with tabs[0]:
    img("correlation", 0.65)
    show(read("correlation").head(10))
with tabs[1]:
    img("heatmap", 0.75)
with tabs[2]:
    img("top_v")
with tabs[3]:
    show(read("skewness"))

section("Chia tập theo thời gian 7:1:2")
st.write("Train học từ quá khứ; Validation và Test nằm sau theo thời gian. Bỏ `Class` và `Time` khỏi đầu vào.")
show(read("split"))

section("Mô hình baseline", "train.py")
st.write("100 cây, `max_depth=6`, `learning_rate=0.1`, `scale_pos_weight=1`, ngưỡng 0,5.")
score_cards("baseline_validation")
img("cm_baseline", 0.45)
st.subheader("Learning curve")
img("learning_curve", 0.8)

section("Tinh chỉnh tham số và ngưỡng")
results = pd.read_csv(RESULT_DIR / "tuning_results.csv")
st.write(f"{len(results)} tổ hợp, early stopping 100 vòng, chọn theo F1 trên Validation. "
         f"Ngưỡng được chọn: **{threshold:.4f}**.")
score_cards("tuned_validation")
show(results, hide_index=True)
img("cm_val", 0.45)

section("Đánh giá trên Test", "main.py")
score_cards("tuned_test")
left, right = st.columns(2)
left.image(str(RESULT_DIR / "cm_test.png"), caption="Confusion matrix")
right.image(str(RESULT_DIR / "precision_recall.png"), caption="Precision–Recall")
st.subheader("Đặc trưng quan trọng nhất (gain)")
img("importance", 0.7)

section("Kết luận")
show(metrics)
gap = metrics.loc["tuned_validation", "f1"] - test["f1"]
st.write(f"F1 trên Test là {test['f1']:.3f}, chênh {gap:.3f} so với Validation. "
         "Ngưỡng được chọn trên Validation nên hãy lấy Test làm kết quả chính.")

st.sidebar.title("Nội dung")
st.sidebar.markdown("\n".join(f"{i + 1}. [{t}](#s{i})" for i, t in enumerate(NAV)))
