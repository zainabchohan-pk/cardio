"""CardioCheck Streamlit app. Loads the bundle produced by train.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import cardiocheck_core as cc

st.set_page_config(page_title="CardioCheck", page_icon="❤️", layout="wide")


@st.cache_resource
def get_bundle():
    """Load the trained bundle; if it is missing (e.g. on a fresh deployment), train it once."""
    if not cc.BUNDLE_PATH.exists():
        if not cc.DATA_PATH.exists():
            st.error(f"Dataset not found: {cc.DATA_PATH.name}. Add it to the repository next to app.py.")
            st.stop()
        import train  # reuse the training pipeline instead of duplicating it
        with st.spinner("No trained model found. Training the models now (first run only, about 1-3 minutes)..."):
            train.main()
    return cc.load_bundle()


def sidebar_inputs(defaults):
    """Sidebar widgets for all 13 features. Returns a one-row DataFrame."""
    st.sidebar.header("Patient inputs")
    values = {}
    for col in cc.FEATURES:
        if col in cc.NUMERIC_RANGES:
            lo, hi, step = cc.NUMERIC_RANGES[col]
            if isinstance(step, float):
                values[col] = st.sidebar.slider(col, float(lo), float(hi), round(defaults[col], 1), float(step))
            else:
                values[col] = st.sidebar.slider(col, int(lo), int(hi), int(round(defaults[col])), int(step))
        else:
            labels = cc.CODED_LABELS[col]
            codes = list(labels)
            idx = codes.index(int(defaults[col])) if int(defaults[col]) in codes else 0
            choice = st.sidebar.selectbox(col, codes, index=idx,
                                          format_func=lambda c, l=labels: f"{c} - {l[c]}", key=col)
            values[col] = choice
    return pd.DataFrame([values], columns=cc.FEATURES)


def show_prediction(model, row, threshold):
    """Risk label and probability for the current inputs."""
    p = float(model.predict_proba(row)[0, 1])
    if p >= threshold:
        st.error(f"### High risk\nEstimated probability of heart disease: **{p:.1%}** (threshold {threshold:.2f})")
    else:
        st.success(f"### Low risk\nEstimated probability of heart disease: **{p:.1%}** (threshold {threshold:.2f})")


def show_metrics(bundle, name, threshold):
    """Test metrics and confusion matrix at the chosen threshold."""
    m = cc.metrics_from_proba(bundle["y_test"], bundle["test_proba"][name], threshold)
    st.subheader(f"Test-set performance: {name} at threshold {threshold:.2f}")
    left, right = st.columns([1, 1])
    for k in ["accuracy", "precision", "recall", "f1"]:
        left.metric(k.capitalize() if k != "f1" else "F1", f"{m[k]:.3f}")
    left.write(f"False positives: **{m['fp']}**, false negatives: **{m['fn']}** "
               f"(test set, {len(bundle['y_test'])} patients)")
    fig, ax = plt.subplots(figsize=(4, 3.2))
    sns.heatmap([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No disease", "Disease"], yticklabels=["No disease", "Disease"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    right.pyplot(fig)
    plt.close(fig)


def show_comparison(bundle):
    """Test and CV comparison table for all models."""
    st.subheader("Model comparison")
    test = bundle["test_table"][["accuracy", "precision", "recall", "f1"]].astype(float)
    test.columns = ["Test Accuracy", "Test Precision", "Test Recall", "Test F1"]
    table = test.join(bundle["cv_table"])
    st.dataframe(table.round(3), width="stretch")
    st.caption("Test metrics use threshold 0.50. CV = stratified 5-fold on the training set.")


def main():
    st.title("❤️ CardioCheck: Heart Disease Risk Screening Assistant")
    st.warning("This tool is for education only and is not a medical diagnosis.")
    bundle = get_bundle()
    names = list(bundle["models"])
    row = sidebar_inputs(bundle["defaults"])
    name = st.sidebar.selectbox("Model", names, index=names.index(bundle["chosen"]))
    threshold = st.sidebar.slider("Decision threshold", 0.30, 0.70, 0.50, 0.05)
    show_prediction(bundle["models"][name], row, threshold)
    show_metrics(bundle, name, threshold)
    show_comparison(bundle)


main()
