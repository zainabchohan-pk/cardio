"""CardioCheck training pipeline: preprocessing, model comparison, tuning, evaluation, bundle."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)

import cardiocheck_core as cc

FIG_DIR = cc.BASE_DIR / "figures"
TAB_DIR = cc.BASE_DIR / "tables"
FLOAT_COLS = ["accuracy", "precision", "recall", "f1"]


# ---------------------------------------------------------------- Step 1
def step1_preprocess():
    """Load data, report missing values, build binary target, split 80/20 (stratified)."""
    df = cc.load_raw()
    print("Shape:", df.shape)
    print("\ndf.isnull().sum():")
    print(df.isnull().sum())
    y = cc.make_binary_target(df)
    X = df[cc.FEATURES]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=cc.RANDOM_STATE)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    return df, X, y, X_train, X_test, y_train, y_test


def plot_class_balance(df, y):
    """Bar chart of disease/no-disease counts and of male/female counts."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cls = y.value_counts().sort_index()
    axes[0].bar(["No disease (0)", "Disease (1)"], cls.values, color=["#4c9f70", "#d9534f"])
    axes[0].set_title("Class balance (binary target)")
    sex = df["sex"].value_counts().sort_index()
    axes[1].bar(["Female (0)", "Male (1)"], sex.values, color=["#e377c2", "#1f77b4"])
    axes[1].set_title("Patients by sex")
    for ax in axes:
        for p in ax.patches:
            ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom")
        ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_balance.png", dpi=150)
    plt.close(fig)


def plot_correlation(df, y):
    """Correlation heatmap of the 13 features and the binary target."""
    data = df[cc.FEATURES].copy()
    data["target"] = y
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Step 2
def cv_summary(model, X_train, y_train, cv):
    """Mean stratified-CV score for each metric."""
    res = cross_validate(model, X_train, y_train, cv=cv, scoring=cc.SCORING)
    return {k: float(res[f"test_{k}"].mean()) for k in cc.SCORING}


def tune_random_forest(X_train, y_train, cv):
    """GridSearchCV over Random Forest hyperparameters, scored by F1."""
    grid = {"clf__n_estimators": [100, 200, 400],
            "clf__max_depth": [None, 3, 5, 8],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2"]}
    pipe = cc.make_pipeline(RandomForestClassifier(random_state=cc.RANDOM_STATE))
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_train, y_train)
    print("\nBest RF params:", gs.best_params_, "| best CV F1:", round(gs.best_score_, 4))
    return gs


def step2_compare(X_train, y_train):
    """Fit all models, cross-validate them, add the tuned Random Forest."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cc.RANDOM_STATE)
    models = cc.build_models()
    rows = {}
    for name, m in models.items():
        rows[name] = cv_summary(m, X_train, y_train, cv)
        m.fit(X_train, y_train)
    gs = tune_random_forest(X_train, y_train, cv)
    models["Random Forest (tuned)"] = gs.best_estimator_
    rows["Random Forest (tuned)"] = cv_summary(clone(gs.best_estimator_), X_train, y_train, cv)
    cv_table = pd.DataFrame(rows).T
    cv_table.columns = ["CV Accuracy", "CV Precision", "CV Recall", "CV F1", "CV ROC AUC"]
    cv_table.index.name = "Model"
    return models, cv_table, gs


# ---------------------------------------------------------------- Step 3
def step3_importance(rf_pipe):
    """Random Forest feature importances, mapped to the transformed column order."""
    names = cc.CONTINUOUS + cc.CODED  # ColumnTransformer output order
    imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=names)
    imp = imp.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index[::-1], imp.values[::-1], color="#1f77b4")
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest feature importances")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    return imp


# ---------------------------------------------------------------- Step 4
def step4_evaluate(models, X_test, y_test):
    """Test-set metrics, probabilities and confusion matrices for every model."""
    rows, probas = {}, {}
    for name, m in models.items():
        probas[name] = m.predict_proba(X_test)[:, 1]
        rows[name] = cc.metrics_from_proba(y_test, probas[name], 0.5)
    test_table = pd.DataFrame(rows).T
    test_table[FLOAT_COLS] = test_table[FLOAT_COLS].astype(float)
    test_table[["tn", "fp", "fn", "tp"]] = test_table[["tn", "fp", "fn", "tp"]].astype(int)
    plot_confusions(test_table)
    plot_metric_bars(test_table)
    return test_table, probas


def plot_confusions(test_table):
    """One figure containing every model's confusion matrix."""
    n = len(test_table)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (name, r) in zip(axes.ravel(), test_table.iterrows()):
        cm = [[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No disease", "Disease"], yticklabels=["No disease", "Disease"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_metric_bars(test_table):
    """Grouped bar chart comparing the four test metrics across models."""
    ax = test_table[FLOAT_COLS].astype(float).plot(kind="bar", figsize=(11, 5), width=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test-set metrics by model (threshold 0.5)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "metrics_comparison.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------- Step 5
def choose_model(cv_table):
    """Within 5 points of best CV accuracy -> highest CV recall -> highest CV F1."""
    best_acc = cv_table["CV Accuracy"].max()
    keep = cv_table[cv_table["CV Accuracy"] >= best_acc - 0.05]
    chosen = keep.sort_values(["CV Recall", "CV F1"], ascending=False).index[0]
    return chosen, list(keep.index), float(best_acc)


def threshold_table(y_test, proba):
    """Metrics, FP and FN of one model at each decision threshold."""
    rows = {t: cc.metrics_from_proba(y_test, proba, t) for t in cc.THRESHOLDS}
    t = pd.DataFrame(rows).T
    t[["fp", "fn"]] = t[["fp", "fn"]].astype(int)
    t.index.name = "Threshold"
    return t[FLOAT_COLS + ["fp", "fn"]].rename(columns={"fp": "False Positives", "fn": "False Negatives"})


def save_outputs(bundle, tables):
    """Write CSV tables and the joblib bundle."""
    for name, tab in tables.items():
        tab.to_csv(TAB_DIR / f"{name}.csv")
    (cc.BASE_DIR / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, cc.BUNDLE_PATH)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    df, X, y, X_train, X_test, y_train, y_test = step1_preprocess()
    plot_class_balance(df, y)
    plot_correlation(df, y)

    models, cv_table, gs = step2_compare(X_train, y_train)
    print("\nCross-validation results:\n", cv_table.round(4))

    imp = step3_importance(models["Random Forest"])
    print("\nTop features:\n", imp.head(5).round(4))

    test_table, probas = step4_evaluate(models, X_test, y_test)
    print("\nTest results:\n", test_table.round(4))

    chosen, kept, best_acc = choose_model(cv_table)
    thr_table = threshold_table(y_test, probas[chosen])
    print("\nChosen model:", chosen, "| kept:", kept)
    print(thr_table.round(4))

    bundle = {"models": models, "cv_table": cv_table, "test_table": test_table,
              "threshold_table": thr_table, "defaults": cc.default_inputs(X_train),
              "chosen": chosen, "y_test": y_test.to_numpy(), "test_proba": probas,
              "feature_importance": imp}
    save_outputs(bundle, {"cv_results": cv_table, "test_results": test_table,
                          "threshold_results": thr_table, "feature_importance": imp.to_frame("importance")})

    results = {
        "n_rows": int(len(df)), "missing": {k: int(v) for k, v in df.isnull().sum().items()},
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "sex_counts": {str(int(k)): int(v) for k, v in df["sex"].value_counts().sort_index().items()},
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "best_params": {k: (v if v is None or isinstance(v, str) else int(v)) for k, v in gs.best_params_.items()},
        "best_grid_f1": float(gs.best_score_),
        "chosen": chosen, "kept": kept, "best_cv_accuracy": best_acc,
        "top_features": [[k, float(v)] for k, v in imp.items()],
    }
    (cc.BASE_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved bundle to", cc.BUNDLE_PATH)


if __name__ == "__main__":
    main()
