from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from codebook import feature_label, format_option

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="ML04 – Mushroom Classification", page_icon="🍄", layout="wide")
st.title("🍄 Phân lớp dữ liệu nấm dạng danh mục")
st.caption("Categorical Naive Bayes và Decision Tree – đồ án cơ sở ngành ML04")

meta_path = MODEL_DIR / "metadata.json"
nb_path = MODEL_DIR / "categorical_nb.pkl"
dt_path = MODEL_DIR / "decision_tree.pkl"
samples_path = DATA_DIR / "test_samples.csv"

if not all(p.exists() for p in [meta_path, nb_path, dt_path, samples_path]):
    st.error("Chưa đủ mô hình hoặc dữ liệu test. Hãy chạy `python train.py` trước.")
    st.stop()


@st.cache_resource
def load_models():
    return joblib.load(nb_path), joblib.load(dt_path)


@st.cache_data
def load_assets():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = pd.read_csv(samples_path, dtype=str).fillna("Unknown")
    return meta, samples


def explain_nb(nb_pipe, sample_df):
    enc = nb_pipe.named_steps["encode"]
    clf = nb_pipe.named_steps["model"]
    x_enc = enc.transform(sample_df)[0]
    classes = list(clf.classes_)
    p_idx, e_idx = classes.index("poisonous"), classes.index("edible")

    rows = []
    for i, col in enumerate(sample_df.columns):
        val = str(sample_df.iloc[0, i])
        code = int(x_enc[i])
        lp_p = float(clf.feature_log_prob_[i][p_idx, code])
        lp_e = float(clf.feature_log_prob_[i][e_idx, code])
        rows.append({
            "Đặc trưng": f"{col}={val}",
            "log P(x|poisonous)": round(lp_p, 4),
            "log P(x|edible)": round(lp_e, 4),
            "Đóng góp (p - e)": round(lp_p - lp_e, 4),
        })
    df = pd.DataFrame(rows)
    return df.reindex(df["Đóng góp (p - e)"].abs().sort_values(ascending=False).index)


def get_tree_path(tree_pipe, sample_df):
    X_enc = tree_pipe.named_steps["prep"].transform(sample_df)
    names = tree_pipe.named_steps["prep"].get_feature_names_out()
    clf = tree_pipe.named_steps["model"]
    t = clf.tree_
    node_ids = clf.decision_path(X_enc).indices

    rules = []
    for nid in node_ids[:-1]:
        feat = names[t.feature[nid]]
        val = float(X_enc[0, t.feature[nid]])
        op = "<=" if val <= t.threshold[nid] else ">"
        rules.append(f"- `{feat}` = {val:.0f} ({op} {t.threshold[nid]:.1f})")
    return rules


def render_results(nb, dt, sample_df, true_label=None):
    left, right = st.columns(2)
    for col, model, label in [(left, nb, "Categorical Naive Bayes"), (right, dt, "Decision Tree")]:
        with col:
            pred = str(model.predict(sample_df)[0])
            proba = model.predict_proba(sample_df)[0]
            st.subheader(label)
            if true_label is not None:
                if pred == true_label:
                    st.success(f"Dự đoán: **{pred.upper()}** (KHỚP nhãn thật: {true_label.upper()})")
                else:
                    st.error(f"Dự đoán: **{pred.upper()}** (SAI — nhãn thật: {true_label.upper()})")
            else:
                st.metric("Nhãn dự đoán", pred.upper())

            for cls, p in zip(model.classes_, proba):
                st.write(f"{cls}: {p:.2%}")
                st.progress(float(p))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Giải thích `CategoricalNB` (log-likelihood ratio)")
        st.caption("Giá trị **> 0** kéo về `poisonous`; giá trị **< 0** kéo về `edible`.")
        exp_df = explain_nb(nb, sample_df)
        chart_df = exp_df.head(10).set_index("Đặc trưng")[["Đóng góp (p - e)"]]
        st.bar_chart(chart_df, horizontal=True)
        with st.expander("Xem chi tiết cả 21 thuộc tính"):
            st.dataframe(exp_df, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### Đường đi luật quyết định (`DecisionTree`)")
        st.caption("Các phép kiểm tra One-Hot từ gốc đến lá quyết định:")
        for rule in get_tree_path(dt, sample_df):
            st.markdown(rule)


metadata, test_samples = load_assets()
nb, dt = load_models()
features = metadata["features"]
categories = metadata["categories"]

st.warning(
    "Demo chỉ phục vụ học tập trên bộ dữ liệu lịch sử UCI Mushroom. "
    "Tuyệt đối không dùng kết quả để nhận diện hoặc quyết định ăn nấm ngoài thực tế."
)

mode = st.radio(
    "Chế độ demo",
    ["Chọn bản ghi có sẵn từ tập test", "Chỉnh thử thuộc tính (what-if)"],
    horizontal=True,
)

if mode == "Chọn bản ghi có sẵn từ tập test":
    flt = st.selectbox(
        "Lọc nhóm bản ghi",
        [
            "CategoricalNB đoán sai (FN/FP)",
            "Tất cả tập test",
            "Cả hai mô hình đoán đúng",
            "Mẫu có stalk-root = Unknown",
        ],
    )

    if flt == "CategoricalNB đoán sai (FN/FP)":
        view = test_samples[test_samples["nb_pred"] != test_samples["true_label"]]
    elif flt == "Cả hai mô hình đoán đúng":
        view = test_samples[
            (test_samples["nb_pred"] == test_samples["true_label"])
            & (test_samples["dt_pred"] == test_samples["true_label"])
        ]
    elif flt == "Mẫu có stalk-root = Unknown":
        view = test_samples[test_samples["stalk-root"] == "Unknown"]
    else:
        view = test_samples

    st.write(f"Số bản ghi phù hợp: **{len(view)}**")
    if len(view) == 0:
        st.info("Không có bản ghi nào thuộc nhóm lọc này.")
        st.stop()

    ids = view["sample_id"].tolist()
    chosen_id = st.selectbox("Chọn mã bản ghi (`sample_id`)", ids)
    row = view[view["sample_id"] == chosen_id].iloc[0]
    true_label = str(row["true_label"])
    sample = pd.DataFrame([{f: str(row[f]) for f in features}], columns=features)

    with st.expander("Xem thông tin 21 thuộc tính của bản ghi đang chọn", expanded=False):
        detail_df = pd.DataFrame([
            {"Thuộc tính": feature_label(f), "Giá trị": format_option(f, str(row[f]))}
            for f in features
        ])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)

    render_results(nb, dt, sample, true_label=true_label)

else:
    base_row = test_samples.iloc[0]
    st.info("Mặc định được nạp từ 1 bản ghi thật trong tập test để tránh tổ hợp giả không có trong dữ liệu.")
    with st.form("prediction_form"):
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(features):
            opts = categories[feature]
            default_val = str(base_row[feature])
            idx = opts.index(default_val) if default_val in opts else 0
            with cols[i % 3]:
                values[feature] = st.selectbox(
                    feature_label(feature),
                    opts,
                    index=idx,
                    format_func=lambda v, f=feature: format_option(f, v),
                )
        submitted = st.form_submit_button("Dự đoán bằng hai mô hình", type="primary")

    if submitted:
        sample = pd.DataFrame([values], columns=features)
        render_results(nb, dt, sample, true_label=None)