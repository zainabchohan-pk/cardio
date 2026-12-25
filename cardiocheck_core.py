"""Shared logic for CardioCheck. Used by both train.py and app.py so nothing is duplicated."""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# The brief requires SVC(probability=True); scikit-learn >= 1.9 flags it as deprecated.
warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*")

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "processed.cleveland.data"
BUNDLE_PATH = BASE_DIR / "models" / "cardiocheck_bundle.joblib"

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CODED = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = CONTINUOUS + CODED

# Readable labels for coded features (used by the Streamlit app and the report).
CODED_LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "Fasting blood sugar <= 120 mg/dl", 1: "Fasting blood sugar > 120 mg/dl"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
# Slider ranges for numeric features: (min, max, step).
NUMERIC_RANGES = {
    "age": (20, 90, 1), "trestbps": (80, 220, 1), "chol": (100, 600, 1),
    "thalach": (60, 220, 1), "oldpeak": (0.0, 7.0, 0.1),
}
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}


def load_raw(path=DATA_PATH):
    """Read the headerless Cleveland file; '?' becomes NaN and everything is numeric."""
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    return df.apply(pd.to_numeric, errors="coerce")


def make_binary_target(df):
    """num 0 -> 0 (no disease), num 1-4 -> 1 (disease)."""
    return (df["num"] > 0).astype(int)


def build_preprocessor():
    """Imputer + scaler fitted only on training data when used inside a Pipeline."""
    cont = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    coded = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("sc", StandardScaler())])
    return ColumnTransformer([("cont", cont, CONTINUOUS), ("coded", coded, CODED)])


def make_pipeline(classifier):
    return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])


def build_models():
    """The five required algorithms, each wrapped in a full preprocessing pipeline."""
    clfs = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(),
    }
    return {name: make_pipeline(c) for name, c in clfs.items()}


def metrics_from_proba(y_true, proba, threshold=0.5):
    """Accuracy/precision/recall/F1 plus confusion matrix at a given threshold."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def default_inputs(X):
    """Median for continuous columns, mode for coded columns."""
    d = {c: float(X[c].median()) for c in CONTINUOUS}
    d.update({c: float(X[c].mode().iloc[0]) for c in CODED})
    return d


def load_bundle(path=BUNDLE_PATH):
    return joblib.load(path)
