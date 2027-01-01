from pathlib import Path
import json
import math
import joblib
import pandas as pd
import streamlit as st
from codebook import FEATURE_LABELS, feature_label, format_option

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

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
    total_log_odds = float(clf.class_log_prior_[p_idx] - clf.class_log_prior_[e_idx])
    for i, col in enumerate(sample_df.columns):
        val = str(sample_df.iloc[0, i])
        code = int(x_enc[i])
        lp_p = float(clf.feature_log_prob_[i][p_idx, code])
        lp_e = float(clf.feature_log_prob_[i][e_idx, code])
        diff = lp_p - lp_e
        total_log_odds += diff
        rows.append({
            "Đặc trưng": f"{col}={val}",
            "Thuộc tính": feature_label(col),
            "Giá trị": format_option(col, val),
            "log P(x|poisonous)": round(lp_p, 4),
            "log P(x|edible)": round(lp_e, 4),
            "Đóng góp (p - e)": round(diff, 4),
        })
    df = pd.DataFrame(rows)
    df = df.reindex(df["Đóng góp (p - e)"].abs().sort_values(ascending=False).index)
    return df, total_log_odds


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
        raw = feat.removeprefix("categorical__")
        if "_" in raw:
            col, cat = raw.rsplit("_", 1)
            rel = "≠" if val <= t.threshold[nid] else "="
            vn_text = f"**{FEATURE_LABELS.get(col, col)}** {rel} `{format_option(col, cat)}`"
            rules.append(f"- {vn_text} *(One-Hot: `{raw} = {val:.0f}` {op} {t.threshold[nid]:.1f})*")
        else:
            rules.append(f"- `{feat}` = {val:.0f} ({op} {t.threshold[nid]:.1f})")
    return rules


def render_formula_breakdown(nb_pipe, tree_pipe, sample_df, exp_df, total_log_odds):
    with st.expander("📐 Chi tiết tính toán xác suất & Entropy cho mẫu này", expanded=False):
        enc = nb_pipe.named_steps["encode"]
        clf = nb_pipe.named_steps["model"]
        x_enc = enc.transform(sample_df)[0]
        classes = list(clf.classes_)
        p_idx, e_idx = classes.index("poisonous"), classes.index("edible")

        n_p, n_e = int(clf.class_count_[p_idx]), int(clf.class_count_[e_idx])
        n_total = n_p + n_e
        prior_p = float(clf.class_log_prior_[p_idx])
        prior_e = float(clf.class_log_prior_[e_idx])
        prior_diff = prior_p - prior_e

        top_feat_expr = str(exp_df.iloc[0]["Đặc trưng"])
        top_col, top_val = top_feat_expr.split("=", 1)
        col_i = list(sample_df.columns).index(top_col)
        code = int(x_enc[col_i])
        alpha = float(clf.alpha)
        k_i = int(clf.n_categories_[col_i])
        c_p = int(clf.category_count_[col_i][p_idx, code])
        c_e = int(clf.category_count_[col_i][e_idx, code])
        p_p = (c_p + alpha) / (n_p + alpha * k_i)
        p_e = (c_e + alpha) / (n_e + alpha * k_i)
        lp_p, lp_e = math.log(p_p), math.log(p_e)

        sum_llr = total_log_odds - prior_diff
        prob_p = 1.0 / (1.0 + math.exp(-total_log_odds))
        prob_e = 1.0 - prob_p

        st.markdown("##### 1. Categorical Naive Bayes + Làm trơn Laplace")
        st.markdown("**Bước 1 — Xác suất tiền nghiệm (Prior trên tập train):**")
        st.latex(
            rf"\ln P(p) - \ln P(e) = \ln\frac{{{n_p}}}{{{n_total}}} - \ln\frac{{{n_e}}}{{{n_total}}} "
            rf"= ({prior_p:.4f}) - ({prior_e:.4f}) = {prior_diff:+.4f}"
        )
        st.markdown(
            f"**Bước 2 — Làm trơn Laplace cho thuộc tính kéo mạnh nhất "
            f"(`{top_col} = {top_val}`, $\\alpha = {alpha:g}$, $K_i = {k_i}$):**"
        )
        st.latex(
            rf"P(x_i \mid p) = \frac{{{c_p} + {alpha:g}}}{{{n_p} + {alpha:g}\times {k_i}}} = {p_p:.6f}"
            rf"\;\Rightarrow\; \ln = {lp_p:.4f}"
        )
        st.latex(
            rf"P(x_i \mid e) = \frac{{{c_e} + {alpha:g}}}{{{n_e} + {alpha:g}\times {k_i}}} = {p_e:.6f}"
            rf"\;\Rightarrow\; \ln = {lp_e:.4f}"
        )
        st.latex(
            rf"\text{{LLR}}_{{{top_col.replace('_', r'\_')}={top_val}}} = ({lp_p:.4f}) - ({lp_e:.4f}) = {lp_p - lp_e:+.4f}"
        )
        st.markdown("**Bước 3 — Cộng đủ 21 thuộc tính và quy đổi Sigmoid:**")
        st.latex(
            rf"\Delta = (\ln P(p) - \ln P(e)) + \sum_{{i=1}}^{{21}} \text{{LLR}}_i "
            rf"= ({prior_diff:+.4f}) + ({sum_llr:+.4f}) = {total_log_odds:+.4f}"
        )
        st.latex(
            rf"P(\text{{poisonous}} \mid x) = \frac{{1}}{{1 + e^{{-({total_log_odds:+.4f})}}}} = {prob_p:.4f}\;({prob_p * 100:.2f}\%),"
            rf"\quad P(\text{{edible}} \mid x) = {prob_e:.4f}\;({prob_e * 100:.2f}\%)"
        )

        st.divider()
        st.markdown("##### 2. Decision Tree — Entropy tại từng nút trên đường đi quyết định")
        st.caption(
            "Công thức $H(S) = -(p_e\\log_2 p_e + p_p\\log_2 p_p)$ "
            "(tính với `class_weight='balanced'` của mô hình đã huấn luyện)."
        )
        X_enc = tree_pipe.named_steps["prep"].transform(sample_df)
        names = tree_pipe.named_steps["prep"].get_feature_names_out()
        clf_dt = tree_pipe.named_steps["model"]
        t = clf_dt.tree_
        node_ids = clf_dt.decision_path(X_enc).indices

        node_rows = []
        for step, nid in enumerate(node_ids, start=1):
            is_leaf = (step == len(node_ids))
            if is_leaf:
                pred_cls = str(clf_dt.predict(X_enc)[0]).upper()
                cond = f"Nút lá → chốt {pred_cls}"
            else:
                feat = names[t.feature[nid]].removeprefix("categorical__")
                val = float(X_enc[0, t.feature[nid]])
                op = "<=" if val <= t.threshold[nid] else ">"
                cond = f"{feat} = {val:.0f} ({op} {t.threshold[nid]:.1f})"
            node_rows.append({
                "Bước": "Lá" if is_leaf else f"Nút {step}",
                "Điều kiện / Kết quả": cond,
                "Số mẫu (train)": int(t.n_node_samples[nid]),
                "Entropy H(S)": round(float(t.impurity[nid]), 4),
            })
        st.dataframe(pd.DataFrame(node_rows), use_container_width=True, hide_index=True)


def render_results(nb, dt, sample_df, true_label=None):
    left, right = st.columns(2)
    preds, confs = {}, {}
    for col, key, model, label in [
        (left, "nb", nb, "Categorical Naive Bayes"),
        (right, "dt", dt, "Decision Tree"),
    ]:
        with col:
            pred = str(model.predict(sample_df)[0])
            proba = model.predict_proba(sample_df)[0]
            preds[key] = pred
            confs[key] = float(proba[list(model.classes_).index(pred)])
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
        exp_df, total_log_odds = explain_nb(nb, sample_df)
        chart_df = exp_df.head(10).set_index("Đặc trưng")[["Đóng góp (p - e)"]]
        st.bar_chart(chart_df, horizontal=True)
        sign = ">" if total_log_odds > 0 else "<"
        st.markdown(
            f"→ **Kết luận `CategoricalNB`:** Tổng log-odds (21 thuộc tính + prior) = "
            f"`{total_log_odds:+.2f}` ({sign} 0) → nghiêng về **{preds['nb'].upper()}** "
            f"(kéo mạnh nhất: `{exp_df.iloc[0]['Đặc trưng']}`)."
        )
        with st.expander("Xem chi tiết cả 21 thuộc tính"):
            detail_cols = ["Thuộc tính", "Giá trị", "log P(x|poisonous)", "log P(x|edible)", "Đóng góp (p - e)"]
            st.dataframe(exp_df[detail_cols], use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### Đường đi luật quyết định (`DecisionTree`)")
        st.caption("Các phép kiểm tra One-Hot từ gốc đến lá quyết định:")
        rules = get_tree_path(dt, sample_df)
        for rule in rules:
            st.markdown(rule)
        st.markdown(
            f"→ **Kết luận `DecisionTree`:** Sau **{len(rules)}** bước kiểm tra, "
            f"nút lá chốt **{preds['dt'].upper()} ({confs['dt']:.2%})**."
        )

    if preds["nb"] != preds["dt"]:
        st.warning(
            f"**Hai mô hình bất đồng:** `DecisionTree` chốt **{preds['dt'].upper()}** "
            f"sau {len(rules)} điều kiện nhánh ngắn, trong khi `CategoricalNB` bị kéo về "
            f"**{preds['nb'].upper()}** do cộng dồn log-likelihood của cả 21 thuộc tính "
            f"(tổng log-odds = `{total_log_odds:+.2f}`)."
        )

    render_formula_breakdown(nb, dt, sample_df, exp_df, total_log_odds)


def render_evaluation_tab(test_samples):
    if not FIG_DIR.exists():
        st.info("Chưa tìm thấy thư mục `figures/`. Hãy chạy `python train.py` trước.")
        return

    st.subheader("1. Đánh giá Accuracy, Precision, Recall (poisonous) & F1")
    metrics_path = FIG_DIR / "model_metrics.csv"
    cv_path = FIG_DIR / "cross_validation_summary.csv"
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Trên tập test độc lập (1.625 mẫu, lớp dương: `poisonous`)**")
        if metrics_path.exists():
            st.dataframe(pd.read_csv(metrics_path).round(4), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Stratified 5-Fold Cross-Validation (tập train)**")
        if cv_path.exists():
            st.dataframe(pd.read_csv(cv_path).round(4), use_container_width=True, hide_index=True)

    comp_img = FIG_DIR / "model_comparison.png"
    if comp_img.exists():
        st.image(str(comp_img), caption="So sánh Accuracy, Precision, Recall (poisonous) và F1 trên tập test", width=680)

    st.divider()
    st.subheader("2. Ma trận nhầm lẫn (Confusion Matrix)")
    m1, m2 = st.columns(2)
    nb_cm = FIG_DIR / "confusion_matrix_categoricalnb.png"
    dt_cm = FIG_DIR / "confusion_matrix_decisiontree.png"
    with m1:
        if nb_cm.exists():
            st.image(str(nb_cm), caption="CategoricalNB (α = 1,0): FP = 7, FN = 81", width=460)
    with m2:
        if dt_cm.exists():
            st.image(str(dt_cm), caption="DecisionTree: FP = 0, FN = 0", width=460)

    with st.expander("📐 Cách tính Accuracy, Precision, Recall (poisonous) & F1", expanded=False):
        y_true = test_samples["true_label"]
        y_nb = test_samples["nb_pred"]
        tp = int(((y_true == "poisonous") & (y_nb == "poisonous")).sum())
        fn = int(((y_true == "poisonous") & (y_nb == "edible")).sum())
        fp = int(((y_true == "edible") & (y_nb == "poisonous")).sum())
        tn = int(((y_true == "edible") & (y_nb == "edible")).sum())
        total = tp + tn + fp + fn
        acc = (tp + tn) / total if total else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

        st.caption(f"Minh họa từ ma trận nhầm lẫn của `CategoricalNB` (TP = {tp}, FN = {fn}, FP = {fp}, TN = {tn}):")
        st.latex(
            rf"\text{{Accuracy}} = \frac{{TP + TN}}{{TP + TN + FP + FN}} = \frac{{{tp} + {tn}}}{{{total}}} = {acc:.4f}\;({acc * 100:.2f}\%)"
        )
        st.latex(
            rf"\text{{Precision}}_{{p}} = \frac{{TP}}{{TP + FP}} = \frac{{{tp}}}{{{tp} + {fp}}} = {prec:.4f}\;({prec * 100:.2f}\%)"
        )
        st.latex(
            rf"\text{{Recall}}_{{p}} = \frac{{TP}}{{TP + FN}} = \frac{{{tp}}}{{{tp} + {fn}}} = {rec:.4f}\;({rec * 100:.2f}\%)"
        )
        st.latex(
            rf"\text{{F1}}_{{p}} = \frac{{2 \times \text{{Precision}} \times \text{{Recall}}}}{{\text{{Precision}} + \text{{Recall}}}} "
            rf"= \frac{{2 \times {prec:.4f} \times {rec:.4f}}}{{{prec:.4f} + {rec:.4f}}} = {f1:.4f}\;({f1 * 100:.2f}\%)"
        )

    st.divider()
    st.subheader("3. Phân tích các đặc trưng & Lỗi False Negative")
    f1_col, f2_col = st.columns(2)
    with f1_col:
        odor_img = FIG_DIR / "odor_vs_class.png"
        if odor_img.exists():
            st.image(str(odor_img), caption="Phân bố lớp theo thuộc tính odor (mùi)", width=520)
    with f2_col:
        imp_img = FIG_DIR / "feature_importance.png"
        if imp_img.exists():
            st.image(str(imp_img), caption="Top 10 đặc trưng One-Hot quan trọng nhất của DecisionTree", width=520)

    f3, f4 = st.columns([3, 2])
    with f3:
        cramer_img = FIG_DIR / "cramers_v_heatmap.png"
        if cramer_img.exists():
            st.image(str(cramer_img), caption="Ma trận Cramér's V kiểm chứng vi phạm giả định độc lập", width=560)
    with f4:
        fn_odor_path = FIG_DIR / "nb_fn_by_odor.csv"
        if fn_odor_path.exists():
            st.markdown("**Phân bố lỗi FN của `CategoricalNB` theo `odor`**")
            st.dataframe(pd.read_csv(fn_odor_path), use_container_width=True, hide_index=True)
        cls_img = FIG_DIR / "class_distribution.png"
        if cls_img.exists():
            st.image(str(cls_img), caption="Phân bố hai lớp dữ liệu", width=380)

    with st.expander("📐 Công thức hệ số tương quan Cramér's V", expanded=False):
        cramer_csv = FIG_DIR / "cramers_v_matrix.csv"
        v_top = 0.7859
        if cramer_csv.exists():
            cmat = pd.read_csv(cramer_csv, index_col=0)
            if "gill-size" in cmat.index and "gill-color" in cmat.columns:
                v_top = float(cmat.loc["gill-size", "gill-color"])
        st.latex(
            rf"V = \sqrt{{\frac{{\chi^2}}{{n \cdot \min(r - 1,\, k - 1)}}}} "
            rf"\quad\text{{(cặp gill-size – gill-color: }} V \approx {v_top:.4f} \approx {v_top:.2f}\text{{)}}"
        )
        st.caption("Giá trị V nằm trong [0, 1]; càng gần 1 hai thuộc tính càng phụ thuộc mạnh, cho thấy giả định độc lập của Naive Bayes bị vi phạm.")

    tree_img = FIG_DIR / "decision_tree.png"
    if tree_img.exists():
        with st.expander("Xem cấu trúc 3 tầng đầu của Decision Tree (bấm nút phóng to ở góc trên phải ảnh để xem rõ)"):
            st.image(str(tree_img), width=1100)

    st.divider()
    st.subheader("4. Khảo sát tham số làm trơn Laplace (α)")
    l1, l2 = st.columns(2)
    with l1:
        lap_img = FIG_DIR / "laplace_smoothing_study.png"
        if lap_img.exists():
            st.image(str(lap_img), caption="Ảnh hưởng của α lên Accuracy, Recall & F1 (poisonous)", width=520)
    with l2:
        lap_csv = FIG_DIR / "laplace_smoothing_study.csv"
        if lap_csv.exists():
            st.dataframe(pd.read_csv(lap_csv).round(4), use_container_width=True, hide_index=True)

    with st.expander("📐 Công thức làm trơn Laplace (α)", expanded=False):
        st.latex(
            r"P(x_i = v \mid C = c) = \frac{N_{icv} + \alpha}{N_{ic} + \alpha \cdot K_i}"
        )
        st.caption(
            "Khi α lớn (1,0 → 5,0), xác suất bị san phẳng mạnh làm mờ tín hiệu của odor nên FN tăng (81 → 106). "
            "Khi hạ α = 0,0001, FN giảm mạnh từ 81 xuống chỉ còn 3 mẫu (Recall đạt 99,62%)."
        )


metadata, test_samples = load_assets()
nb, dt = load_models()
features = metadata["features"]
categories = metadata["categories"]

st.warning(
    "Demo chỉ phục vụ học tập trên bộ dữ liệu lịch sử UCI Mushroom. "
    "Tuyệt đối không dùng kết quả để nhận diện hoặc quyết định ăn nấm ngoài thực tế."
)

all_label_map = {
    sid: (
        f"{sid} — {'EDIBLE (ăn được)' if lbl == 'edible' else 'POISONOUS (có độc)'}"
        + (" | NB sai" if nb_p != lbl else "")
    )
    for sid, lbl, nb_p in zip(
        test_samples["sample_id"], test_samples["true_label"], test_samples["nb_pred"]
    )
}

tab_demo, tab_eval = st.tabs(["🔎 Demo dự đoán từng mẫu", "📊 Đánh giá & Phân tích đặc trưng"])

with tab_demo:
    mode = st.radio(
        "Chế độ demo",
        ["Chọn bản ghi có sẵn từ tập test", "Chỉnh thử thuộc tính (what-if)"],
        horizontal=True,
    )

    if mode == "Chọn bản ghi có sẵn từ tập test":
        flt_options = [
            "CategoricalNB đoán sai (FN/FP)",
            "Mẫu ăn được (edible)",
            "Mẫu có độc (poisonous)",
            "Tất cả tập test",
            "Cả hai mô hình đoán đúng",
            "Mẫu có stalk-root = Unknown",
        ]
        saved_flt = st.session_state.get("saved_flt")
        flt_idx = flt_options.index(saved_flt) if saved_flt in flt_options else 0
        flt = st.selectbox("Lọc nhóm bản ghi", flt_options, index=flt_idx)
        st.session_state["saved_flt"] = flt

        if flt == "CategoricalNB đoán sai (FN/FP)":
            view = test_samples[test_samples["nb_pred"] != test_samples["true_label"]]
        elif flt == "Mẫu ăn được (edible)":
            view = test_samples[test_samples["true_label"] == "edible"]
        elif flt == "Mẫu có độc (poisonous)":
            view = test_samples[test_samples["true_label"] == "poisonous"]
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
        else:
            ids = view["sample_id"].tolist()
            saved_id = st.session_state.get("saved_sample_id")
            id_idx = ids.index(saved_id) if saved_id in ids else 0
            chosen_id = st.selectbox(
                "Chọn mã bản ghi (`sample_id`)",
                ids,
                index=id_idx,
                format_func=lambda sid: all_label_map.get(sid, sid),
            )
            st.session_state["saved_sample_id"] = chosen_id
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
        all_ids = test_samples["sample_id"].tolist()
        saved_id = st.session_state.get("saved_sample_id")
        base_idx = all_ids.index(saved_id) if saved_id in all_ids else None
        base_id = st.selectbox(
            "Nạp thuộc tính gốc từ mã bản ghi (`sample_id`)",
            all_ids,
            index=base_idx,
            placeholder="Chọn hoặc gõ mã bản ghi (ví dụ: 3444)...",
            format_func=lambda sid: all_label_map.get(sid, sid),
        )
        if base_id is None:
            st.info("Hãy chọn hoặc gõ một mã bản ghi ở trên để hiển thị 21 thuộc tính của mẫu đó.")
        else:
            st.session_state["saved_sample_id"] = base_id
            base_row = test_samples[test_samples["sample_id"] == base_id].iloc[0]
            st.info(
                f"Đang nạp sẵn 21 thuộc tính của bản ghi `{base_id}` "
                f"(nhãn thật: **{str(base_row['true_label']).upper()}**). "
                "Bạn có thể chỉnh bất kỳ thuộc tính nào bên dưới để thử nghiệm what-if."
            )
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
                            key=f"whatif_{base_id}_{feature}",
                            format_func=lambda v, f=feature: format_option(f, v),
                        )
                submitted = st.form_submit_button("Dự đoán bằng hai mô hình", type="primary")

            if submitted:
                sample = pd.DataFrame([values], columns=features)
                render_results(nb, dt, sample, true_label=None)

with tab_eval:
    render_evaluation_tab(test_samples)