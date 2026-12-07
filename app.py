from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT/"models"
st.set_page_config(page_title="ML04 – Mushroom Classification", page_icon="🍄", layout="wide")
st.title("🍄 Phân lớp dữ liệu nấm dạng danh mục")
st.caption("Categorical Naive Bayes và Decision Tree – đồ án học thuật ML04")

meta_path = MODEL_DIR/"metadata.json"
nb_path = MODEL_DIR/"categorical_nb.pkl"
dt_path = MODEL_DIR/"decision_tree.pkl"
if not all(p.exists() for p in [meta_path, nb_path, dt_path]):
    st.error("Chưa có mô hình. Hãy chạy `python train.py` trước.")
    st.stop()

metadata = json.loads(meta_path.read_text(encoding="utf-8"))
nb = joblib.load(nb_path)
dt = joblib.load(dt_path)
features = metadata["features"]
categories = metadata["categories"]

st.warning("Demo chỉ phục vụ học tập trên dữ liệu UCI. Không dùng kết quả để nhận diện hoặc quyết định ăn nấm ngoài thực tế.")
st.write("Chọn đặc điểm danh mục của một mẫu trong dữ liệu, sau đó so sánh dự đoán của hai mô hình.")

with st.form("prediction_form"):
    values = {}
    cols = st.columns(3)
    for i, feature in enumerate(features):
        opts = categories[feature]
        default = "Unknown" if "Unknown" in opts else opts[0]
        with cols[i % 3]:
            values[feature] = st.selectbox(feature, opts, index=opts.index(default))
    submitted = st.form_submit_button("Dự đoán bằng hai mô hình", type="primary")

if submitted:
    sample = pd.DataFrame([values], columns=features)
    left, right = st.columns(2)
    for col, model, label in [(left, nb, "Categorical Naive Bayes"), (right, dt, "Decision Tree")]:
        with col:
            pred = model.predict(sample)[0]
            proba = model.predict_proba(sample)[0]
            st.subheader(label)
            st.metric("Nhãn dự đoán", str(pred).upper())
            st.write("Xác suất mô hình:")
            for cls, p in zip(model.classes_, proba):
                st.write(f"{cls}: {p:.2%}")
                st.progress(float(p))
