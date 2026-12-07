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

ROOT = Path(__file__).resolve().parent
DATA_DIR, MODEL_DIR, FIG_DIR = ROOT/"data", ROOT/"models", ROOT/"figures"
for p in (DATA_DIR, MODEL_DIR, FIG_DIR):
    p.mkdir(exist_ok=True)

TARGET = "class"
RANDOM_STATE = 42
TEST_SIZE = 0.20

def load_data():
    """Download official UCI Mushroom data through ucimlrepo."""
    ds = fetch_ucirepo(id=73)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    # Preserve the 2,480 '?' stalk-root observations as an explicit category.
    X = X.astype("object").replace({"?": "Unknown"})
    X = X.fillna("Unknown").astype(str)
    y = y.astype(str).str.strip().str.lower()
    # UCI source labels: e = edible, p = poisonous.
    y = y.replace({"e": "edible", "p": "poisonous"})
    df = X.copy()
    df[TARGET] = y.values
    df.to_csv(DATA_DIR/"mushroom.csv", index=False)
    return X, y


def make_nb_pipeline(X_train):
    # Ma hoa cac gia tri danh muc thanh so nguyen khong am.
    categories = [
        np.array(["__UNKNOWN__"] + sorted(
            X_train[c].astype(str).unique().tolist()
        ))
        for c in X_train.columns
    ]

    # Danh rieng mot ma so khong trung voi cac danh muc da biet.
    unknown_code = max(len(x) for x in categories)

    encoder = OrdinalEncoder(
        categories=categories,
        handle_unknown="use_encoded_value",
        unknown_value=unknown_code,
        dtype=np.int64
    )

    return Pipeline([
        ("encode", encoder),
        ("model", CategoricalNB(
            alpha=1.0,
            min_categories=unknown_code + 1
        ))
    ])


def make_tree_pipeline(X_train):
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(X_train.columns))
    ], remainder="drop")
    return Pipeline([
        ("prep", prep),
        ("model", DecisionTreeClassifier(
            criterion="entropy", max_depth=8, min_samples_leaf=2,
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

def main():
    X, y = load_data()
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
        "features": list(X.columns),
        "categories": {c: sorted(X[c].astype(str).unique().tolist()) for c in X.columns},
        "labels": ["edible", "poisonous"],
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE
    }
    (MODEL_DIR/"metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    comparison = pd.DataFrame([
        {k: v for k, v in nb_result.items() if k != "classification_report"},
        {k: v for k, v in dt_result.items() if k != "classification_report"}
    ])
    comparison.to_csv(FIG_DIR/"model_metrics.csv", index=False)
    plt.figure(figsize=(8, 4.5))
    plot_df = comparison.set_index("model")[["accuracy", "precision_poisonous", "recall_poisonous", "f1_poisonous"]]
    plot_df.plot(kind="bar", ylim=(0, 1), rot=0)
    plt.ylabel("Score")
    plt.title("Model comparison on the held-out test set")
    plt.tight_layout()
    plt.savefig(FIG_DIR/"model_comparison.png", dpi=160)
    plt.close()

    # Draw a readable, depth-limited view of the decision tree.
    tree_model = tree.named_steps["model"]
    feature_names = tree.named_steps["prep"].get_feature_names_out()
    plt.figure(figsize=(22, 10))
    plot_tree(tree_model, feature_names=feature_names, class_names=tree_model.classes_,
              filled=True, rounded=True, max_depth=3, fontsize=7)
    plt.title("Decision Tree (first 3 levels shown)")
    plt.tight_layout()
    plt.savefig(FIG_DIR/"decision_tree.png", dpi=160)
    plt.close()

    print("\nSaved models, metadata, metrics and figures.")
    print("IMPORTANT: educational dataset demonstration only; never use predictions to decide whether a real mushroom is safe to eat.")

if __name__ == "__main__":
    main()
