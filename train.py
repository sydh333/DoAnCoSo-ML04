from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score)
import joblib
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent
DATA_DIR, MODEL_DIR, FIG_DIR = ROOT/"data", ROOT/"models", ROOT/"figures"
for p in (DATA_DIR, MODEL_DIR, FIG_DIR):
    p.mkdir(exist_ok=True)

TARGET = "class"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_data(force_download=False):
    """Load Mushroom data from local CSV or download from UCI."""
    csv_path = DATA_DIR / "mushroom.csv"

    # Read local data if available
    if csv_path.exists() and not force_download:
        print("Loading dataset from local CSV...")
        df = pd.read_csv(csv_path, dtype=str).fillna("Unknown")
        X = df.drop(columns=[TARGET])
        y = df[TARGET].astype(str).str.strip().str.lower()
        return X, y

    # Download data from UCI if CSV does not exist
    print("Downloading Mushroom dataset from UCI...")
    ds = fetch_ucirepo(id=73)

    X = (
        ds.data.features.copy()
        .astype("object")
        .replace({"?": "Unknown"})
        .fillna("Unknown")
        .astype(str)
    )

    y = ds.data.targets.copy()

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    y = (
        y.astype(str)
        .str.strip()
        .str.lower()
        .replace({"e": "edible", "p": "poisonous"})
    )

    df = X.copy()
    df[TARGET] = y.values
    df.to_csv(csv_path, index=False)

    print("Dataset saved to:", csv_path)

    return X, y

def make_nb_pipeline(X_train, alpha=1.0):
    transformers = []
    min_cats = []

    for col in X_train.columns:
        vals = sorted(X_train[col].astype(str).unique().tolist())
        transformers.append((
            col,
            OrdinalEncoder(
                categories=[vals],
                handle_unknown="use_encoded_value",
                unknown_value=len(vals),  # mã riêng cho giá trị chưa thấy của cột này
                dtype=np.int64,
            ),
            [col],
        ))
        min_cats.append(len(vals) + 1)  # K_i = số giá trị train + 1 ô cho chưa thấy

    return Pipeline([
        ("encode", ColumnTransformer(transformers, remainder="drop")),
        ("model", CategoricalNB(
            alpha=alpha,
            min_categories=np.array(min_cats, dtype=np.int64),
        )),
    ])


def make_tree_pipeline(X_train):
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(X_train.columns))
    ], remainder="drop")
    return Pipeline([
        ("prep", prep),
        ("model", DecisionTreeClassifier(
            criterion="entropy", max_depth=8, min_samples_leaf=2,
            min_impurity_decrease=1e-7,
            random_state=RANDOM_STATE, class_weight="balanced"
        ))
    ])

def save_confusion(y_true, y_pred, name, title):
    labels = ["edible", "poisonous"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR/name, dpi=160)
    plt.close()
    return cm

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    # Explicitly set poisonous as positive class for safety-focused recall.
    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_poisonous": precision_score(y_test, pred, pos_label="poisonous", zero_division=0),
        "recall_poisonous": recall_score(y_test, pred, pos_label="poisonous", zero_division=0),
        "f1_poisonous": f1_score(y_test, pred, pos_label="poisonous", zero_division=0),
        "classification_report": classification_report(y_test, pred, labels=["edible", "poisonous"], zero_division=0, output_dict=True)
    }
    cm = save_confusion(y_test, pred, f"confusion_matrix_{name.lower().replace(' ', '_')}.png",
                        f"Confusion matrix – {name}")
    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, labels=["edible", "poisonous"], zero_division=0))
    print("Confusion matrix [edible, poisonous]:\n", cm)
    return result, pred
def cross_validate_models(X_train, y_train):
    """Evaluate both models using stratified 5-fold cross-validation."""

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for name in ["CategoricalNB", "DecisionTree"]:
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X_train, y_train), start=1
        ):
            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]

            if name == "CategoricalNB":
                model = make_nb_pipeline(X_fold_train)
            else:
                model = make_tree_pipeline(X_fold_train)

            model.fit(X_fold_train, y_fold_train)
            pred = model.predict(X_fold_val)

            scores = {
                "model": name,
                "fold": fold,
                "accuracy": accuracy_score(y_fold_val, pred),
                "precision_poisonous": precision_score(
                    y_fold_val, pred,
                    pos_label="poisonous",
                    zero_division=0
                ),
                "recall_poisonous": recall_score(
                    y_fold_val, pred,
                    pos_label="poisonous",
                    zero_division=0
                ),
                "f1_poisonous": f1_score(
                    y_fold_val, pred,
                    pos_label="poisonous",
                    zero_division=0
                )
            }

            fold_scores.append(scores)

        results.extend(fold_scores)

    cv_df = pd.DataFrame(results)

    print("\n===== 5-FOLD CROSS-VALIDATION =====")
    print(cv_df.to_string(index=False))

    summary = cv_df.groupby("model").agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        precision_mean=("precision_poisonous", "mean"),
        recall_mean=("recall_poisonous", "mean"),
        f1_mean=("f1_poisonous", "mean")
    )

    print("\n===== CROSS-VALIDATION SUMMARY =====")
    print(summary.round(4))

    cv_df.to_csv(FIG_DIR / "cross_validation_results.csv", index=False)
    summary.to_csv(FIG_DIR / "cross_validation_summary.csv")

    return summary
def save_eda_plots(X, y):
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=y, order=["edible", "poisonous"])
    for container in ax.containers:
        ax.bar_label(container)
    plt.title("Class distribution (UCI Mushroom)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=160)
    plt.close()

    ct = pd.crosstab(X["odor"], y)[["edible", "poisonous"]]
    ct.plot(kind="bar", stacked=True, figsize=(7, 4))
    plt.title("Odor vs Class distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "odor_vs_class.png", dpi=160)
    plt.close()


def study_laplace_smoothing(X_train, y_train, X_test, y_test):
    alphas = [1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0]
    rows = []
    for a in alphas:
        m = make_nb_pipeline(X_train, alpha=a).fit(X_train, y_train)
        p = m.predict(X_test)
        fn = int(((y_test == "poisonous") & (p == "edible")).sum())
        fp = int(((y_test == "edible") & (p == "poisonous")).sum())
        rows.append({
            "alpha": a,
            "accuracy": accuracy_score(y_test, p),
            "precision_poisonous": precision_score(y_test, p, pos_label="poisonous", zero_division=0),
            "recall_poisonous": recall_score(y_test, p, pos_label="poisonous", zero_division=0),
            "f1_poisonous": f1_score(y_test, p, pos_label="poisonous", zero_division=0),
            "FN": fn,
            "FP": fp,
        })
    df_a = pd.DataFrame(rows)
    df_a.to_csv(FIG_DIR / "laplace_smoothing_study.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(df_a["alpha"], df_a["recall_poisonous"], marker="o", label="Recall (poisonous)")
    plt.plot(df_a["alpha"], df_a["f1_poisonous"], marker="s", label="F1 (poisonous)")
    plt.plot(df_a["alpha"], df_a["accuracy"], marker="^", label="Accuracy")
    plt.xscale("log")
    plt.xlabel("alpha (log scale)")
    plt.ylabel("Score")
    plt.title("Effect of Laplace smoothing on CategoricalNB")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "laplace_smoothing_study.png", dpi=160)
    plt.close()
    print("\n===== LAPLACE SMOOTHING STUDY =====")
    print(df_a.to_string(index=False))
    return df_a


def cramers_v(s1, s2):
    table = pd.crosstab(s1, s2)
    chi2, _, _, _ = chi2_contingency(table)
    n = table.sum().sum()
    r, k = table.shape
    return np.sqrt(chi2 / (n * max(min(r - 1, k - 1), 1)))


def save_feature_analysis(X_train, tree):
    cols = [
        "odor", "bruises", "gill-size", "gill-color", "ring-type",
        "spore-print-color", "stalk-surface-above-ring", "stalk-root", "habitat",
    ]
    mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for c1 in cols:
        for c2 in cols:
            mat.loc[c1, c2] = cramers_v(X_train[c1], X_train[c2])
    mat.to_csv(FIG_DIR / "cramers_v_matrix.csv")
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=1)
    plt.title("Cramér's V between key categorical features")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cramers_v_heatmap.png", dpi=160)
    plt.close()

    fnames = tree.named_steps["prep"].get_feature_names_out()
    imps = pd.Series(tree.named_steps["model"].feature_importances_, index=fnames)
    top10 = imps.sort_values(ascending=False).head(10)[::-1]
    top10.plot(kind="barh", figsize=(7.5, 4.5))
    plt.title("Top 10 Decision Tree feature importances")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=160)
    plt.close()


def export_error_and_nb_explanation(nb, X_test, y_test, nb_pred):
    fn_mask = (y_test == "poisonous") & (nb_pred == "edible")
    fn_df = X_test.loc[fn_mask].copy()
    fn_df["odor"].value_counts().rename_axis("odor").reset_index(name="fn_count") \
        .to_csv(FIG_DIR / "nb_fn_by_odor.csv", index=False)

    sample = fn_df.iloc[[0]] if len(fn_df) else X_test.iloc[[0]]
    enc = nb.named_steps["encode"]
    clf = nb.named_steps["model"]
    x_enc = enc.transform(sample)[0]
    classes = list(clf.classes_)
    p_idx, e_idx = classes.index("poisonous"), classes.index("edible")

    details = []
    for i, col in enumerate(sample.columns):
        code = int(x_enc[i])
        lp_p = float(clf.feature_log_prob_[i][p_idx, code])
        lp_e = float(clf.feature_log_prob_[i][e_idx, code])
        details.append({
            "feature": col,
            "value": str(sample.iloc[0, i]),
            "log_p_poisonous": lp_p,
            "log_p_edible": lp_e,
            "log_likelihood_ratio_p_vs_e": lp_p - lp_e,
        })
    payload = {
        "sample_index": int(sample.index[0]),
        "true_label": str(y_test.loc[sample.index[0]]),
        "predicted_proba": dict(zip(classes, map(float, nb.predict_proba(sample)[0]))),
        "class_log_prior": dict(zip(classes, map(float, clf.class_log_prior_))),
        "feature_contributions": sorted(details, key=lambda d: abs(d["log_likelihood_ratio_p_vs_e"]), reverse=True),
    }
    (FIG_DIR / "nb_sample_explanation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_sanity_checks(X_train, X_test, nb, tree):
    assert X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0
    assert (X_train == "?").sum().sum() == 0 and (X_test == "?").sum().sum() == 0
    assert len(set(X_train.index) & set(X_test.index)) == 0, "Data leakage detected!"

    unseen = X_test.iloc[[0]].copy()
    unseen.iloc[0, 0] = "__TOTALLY_NEW_VALUE__"
    for name, model in [("CategoricalNB", nb), ("DecisionTree", tree)]:
        proba = model.predict_proba(unseen)[0]
        assert np.isclose(proba.sum(), 1.0), f"{name} proba does not sum to 1"
    print("All sanity checks passed.")
def main():
    X, y = load_data()

    constant_cols = [c for c in X.columns if X[c].nunique() <= 1]
    print("Constant columns dropped:", constant_cols)
    X = X.drop(columns=constant_cols)

    print("Dataset shape:", X.shape)
    print("Class distribution:\n", y.value_counts())
    print("Unknown values in stalk-root:", int((X["stalk-root"] == "Unknown").sum()) if "stalk-root" in X else "check column name")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    cv_summary = cross_validate_models(X_train, y_train)
    nb = make_nb_pipeline(X_train)
    tree = make_tree_pipeline(X_train)
    nb.fit(X_train, y_train)
    tree.fit(X_train, y_train)

    nb_result, nb_pred = evaluate("CategoricalNB", nb, X_test, y_test)
    dt_result, dt_pred = evaluate("DecisionTree", tree, X_test, y_test)

    joblib.dump(nb, MODEL_DIR/"categorical_nb.pkl")
    joblib.dump(tree, MODEL_DIR/"decision_tree.pkl")
    metadata = {
        "features": list(X_train.columns),
        "categories": {c: sorted(X_train[c].astype(str).unique().tolist()) for c in X_train.columns},
        "dropped_constant_columns": constant_cols,
        "labels": ["edible", "poisonous"],
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE
    }
    (MODEL_DIR/"metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    test_samples = X_test.copy()
    test_samples["true_label"] = y_test.values
    test_samples["nb_pred"] = nb_pred
    test_samples["dt_pred"] = dt_pred
    test_samples["sample_id"] = X_test.index
    test_samples.to_csv(DATA_DIR / "test_samples.csv", index=False)
    save_eda_plots(X, y)
    study_laplace_smoothing(X_train, y_train, X_test, y_test)
    save_feature_analysis(X_train, tree)
    export_error_and_nb_explanation(nb, X_test, y_test, nb_pred)
    run_sanity_checks(X_train, X_test, nb, tree)
    comparison = pd.DataFrame([
        {k: v for k, v in nb_result.items() if k != "classification_report"},
        {k: v for k, v in dt_result.items() if k != "classification_report"}
    ])
    comparison.to_csv(FIG_DIR/"model_metrics.csv", index=False)
    plot_df = comparison.set_index("model")[["accuracy", "precision_poisonous", "recall_poisonous", "f1_poisonous"]]
    ax = plot_df.plot(kind="bar", ylim=(0, 1.08), rot=0, figsize=(8, 4.8))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.ylabel("Score")
    plt.title("Model comparison on the held-out test set", pad=38)
    plt.tight_layout()
    plt.savefig(FIG_DIR/"model_comparison.png", dpi=160)
    plt.close()

    # Draw a readable, depth-limited view of the decision tree.
    tree_model = tree.named_steps["model"]
    feature_names = [
        f.removeprefix("categorical__")
        for f in tree.named_steps["prep"].get_feature_names_out()
    ]
    plt.figure(figsize=(12, 6.5))
    plot_tree(tree_model, feature_names=feature_names, class_names=tree_model.classes_,
              filled=True, rounded=True, max_depth=3, fontsize=10, precision=1)
    plt.title("Decision Tree (first 3 levels shown)", fontsize=13, fontweight="bold")
    plt.tight_layout(pad=0.3)
    plt.savefig(FIG_DIR/"decision_tree.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved models, metadata, metrics and figures.")
    print("IMPORTANT: educational dataset demonstration only; never use predictions to decide whether a real mushroom is safe to eat.")

if __name__ == "__main__":
    main()
