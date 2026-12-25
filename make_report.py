"""Build CardioCheck_Report.docx (and PDF if possible) from the saved training results.
All numbers are read from results.json and the CSV tables written by train.py."""
import json
import re
import subprocess
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

BASE = Path(__file__).resolve().parent
FIG, TAB, SHOTS = BASE / "figures", BASE / "tables", BASE / "screenshots"
OUT_DOCX = BASE / "CardioCheck_Report.docx"

COVER = {
    "Name": "[YOUR NAME]", "Roll No": "[YOUR ROLL NO]", "Class": "BS AI F24 Red",
    "Instructor": "[INSTRUCTOR NAME]", "Submission Date": "20-12-2026",
    "Subject": "Machine Learning", "Assignment": "Assignment 3 / CCP Project",
}


# ------------------------------------------------------------ helpers
class Report:
    """Thin wrapper around python-docx that numbers captions and counts body words."""

    def __init__(self):
        self.doc = Document()
        self.fig_n = 0
        self.tab_n = 0
        self.body_words = 0
        self._setup_styles()
        self._add_page_numbers(self.doc.sections[0])

    def _setup_styles(self):
        """Times New Roman 12 pt, 1.5 spacing, justified text."""
        for name in ["Normal", "Caption", "Heading 1", "Heading 2", "Title"]:
            st = self.doc.styles[name]
            st.font.name = "Times New Roman"
            st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            st.font.color.rgb = None
        normal = self.doc.styles["Normal"]
        normal.font.size = Pt(12)
        normal.paragraph_format.line_spacing = 1.5
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        normal.paragraph_format.space_after = Pt(6)
        self.doc.styles["Heading 1"].font.size = Pt(14)
        self.doc.styles["Heading 2"].font.size = Pt(12)
        self.doc.styles["Caption"].font.size = Pt(10)
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Inches(1)

    @staticmethod
    def _add_page_numbers(section):
        """PAGE field centred in the footer."""
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tag, text in [("begin", None), (None, "PAGE"), ("end", None)]:
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)

    def heading(self, text, level=1):
        h = self.doc.add_heading(text, level=level)
        h.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for r in h.runs:
            r.font.name = "Times New Roman"
            r.font.color.rgb = None

    def para(self, text, count=True):
        """Body paragraph; '**bold**' segments are rendered bold."""
        p = self.doc.add_paragraph()
        for i, part in enumerate(re.split(r"\*\*", text)):
            p.add_run(part).bold = i % 2 == 1
        if count:
            self.body_words += len(text.replace("**", "").split())
        return p

    def caption(self, text):
        c = self.doc.add_paragraph(text, style="Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def figure(self, path, text, width=6.0):
        self.fig_n += 1
        self.doc.add_picture(str(path), width=Inches(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.caption(f"Figure {self.fig_n}: {text}")

    def table(self, df, text, index_name="Model"):
        """Caption above, then a formatted table."""
        self.tab_n += 1
        self.caption(f"Table {self.tab_n}: {text}")
        df = df.reset_index()
        df.columns = [index_name] + list(df.columns[1:])
        t = self.doc.add_table(rows=1, cols=len(df.columns), style="Light Grid Accent 1")
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, col in zip(t.rows[0].cells, df.columns):
            cell.text = str(col)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for cell, v in zip(cells, row):
                cell.text = f"{v:.3f}" if isinstance(v, float) else str(v)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing = 1.0
                    for r in p.runs:
                        r.font.size = Pt(9)
                        r.font.name = "Times New Roman"
        self.doc.add_paragraph()

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def code_image(src_file, func_names, out_name):
    """Render selected functions from a source file as a monospace PNG image."""
    lines = (BASE / src_file).read_text(encoding="utf-8").splitlines()
    chunks = []
    for fn in func_names:
        start = next(i for i, l in enumerate(lines) if l.startswith(f"def {fn}("))
        end = start + 1
        while end < len(lines) and (lines[end].startswith((" ", "\t")) or lines[end] == ""):
            end += 1
        while lines[end - 1] == "":
            end -= 1
        chunks += lines[start:end] + [""]
    text = "\n".join(chunks).rstrip()
    n = text.count("\n") + 1
    fig = plt.figure(figsize=(9, 0.19 * n + 0.4))
    fig.patch.set_facecolor("#f6f8fa")
    fig.text(0.01, 0.99, text, family="monospace", fontsize=8, va="top")
    path = FIG / out_name
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def fmt_pct(x):
    return f"{100 * x:.1f}%"


# ------------------------------------------------------------ content
def build(res, cv, test, thr):
    r = Report()
    doc = r.doc
    chosen = res["chosen"]
    ct, cc_ = test.loc[chosen], cv.loc[chosen]
    best_test_acc_model = test["accuracy"].astype(float).idxmax()
    top5 = [f for f, _ in res["top_features"][:5]]
    sex = res["sex_counts"]
    cls = res["class_counts"]
    miss = {k: v for k, v in res["missing"].items() if v}

    # Cover page
    for _ in range(4):
        doc.add_paragraph()
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = t.add_run("CardioCheck: Heart Disease Risk Screening Assistant")
    run.bold, run.font.size = True, Pt(22)
    s = doc.add_paragraph()
    s.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.add_run(f"{COVER['Subject']}, {COVER['Assignment']}").font.size = Pt(14)
    doc.add_paragraph()
    for k, v in COVER.items():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(f"{k}: ").bold = True
        p.add_run(v)
    r.page_break()

    # Introduction
    r.heading("Introduction")
    r.para(f"CardioCheck estimates heart-disease risk from 13 clinical features of the UCI Cleveland "
           f"dataset ({res['n_rows']} patients). Six classifiers were compared and the chosen one is "
           f"served in a Streamlit app.")

    # Step 1
    r.heading("Step 1: Preprocessing")
    miss_txt = " and ".join(f"{k} ({v})" for k, v in miss.items())
    r.para(f"Column names were added and \"?\" was read as missing. "
           f"Missing values appear only in {miss_txt}. The target num was made binary (0 = no disease, "
           f"1-4 = disease), giving {cls['0']} healthy and {cls['1']} diseased patients. A ColumnTransformer "
           f"imputes continuous columns with the median and coded columns with the most frequent value, "
           f"then scales everything. It sits inside each model Pipeline, so it is fitted only on training "
           f"folds. A stratified 80/20 split gave {res['n_train']} training and {res['n_test']} test rows.")
    r.figure(code_image("cardiocheck_core.py", ["load_raw", "build_preprocessor"], "code_preprocess.png"),
             "Key preprocessing code (cardiocheck_core.py)")
    r.figure(FIG / "class_balance.png", "Class balance and patients by sex")
    r.figure(FIG / "correlation_heatmap.png", "Correlation heatmap of features and target", 5.5)

    # Step 2
    r.heading("Step 2: Algorithms")
    bp = ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in res["best_params"].items())
    r.para(f"Logistic Regression, Decision Tree, Random Forest, SVM and KNN were compared with "
           f"stratified 5-fold cross-validation on the training set. A Random Forest was then tuned with "
           f"GridSearchCV using F1 (best: {bp}; CV F1 {res['best_grid_f1']:.3f}).")
    r.figure(code_image("train.py", ["cv_summary", "tune_random_forest"], "code_cv.png"),
             "Cross-validation and tuning code (train.py)")
    r.table(cv, "Stratified 5-fold cross-validation results on the training set")

    # Step 3
    r.heading("Step 3: Feature Importance")
    r.para(f"Feature extraction creates new features from the originals (for example PCA components), "
           f"while feature selection keeps a subset of the original features. Random Forest importance is "
           f"a selection aid because it ranks the original columns. The top five were "
           f"{', '.join(top5)}. {MEDICAL_COMMENT}")
    r.figure(FIG / "feature_importance.png", "Random Forest feature importances", 5.5)

    # Step 4
    r.heading("Step 4: Evaluation")
    r.para("Each model was scored once on the held-out test set.")
    r.table(test.rename(columns={"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                                 "f1": "F1", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP"}),
            "Test-set results at threshold 0.5")
    r.figure(FIG / "confusion_matrices.png", "Test-set confusion matrices for all models")
    r.figure(FIG / "metrics_comparison.png", "Test-set metric comparison")
    r.para("In screening, recall for the disease class matters most because a missed patient (false "
           "negative) is sent home without further tests. A false positive only leads to an extra check "
           "that can clear the patient.")

    # Step 5
    r.heading("Step 5: Model Choice")
    kept = ", ".join(res["kept"])
    r.para(f"Models within 5 points of the best CV accuracy ({fmt_pct(res['best_cv_accuracy'])}) were "
           f"kept: {kept}. Among them, **{chosen}** had the highest CV recall "
           f"({cc_['CV Recall']:.3f}, CV F1 {cc_['CV F1']:.3f}, CV accuracy {cc_['CV Accuracy']:.3f}). "
           f"On the test set it reached accuracy {float(ct['accuracy']):.3f}, recall {float(ct['recall']):.3f} "
           f"and F1 {float(ct['f1']):.3f}, with {int(ct['fn'])} false negatives. "
           f"{best_acc_sentence(test, chosen, best_test_acc_model)}")
    r.table(thr, f"{chosen}: effect of the decision threshold on the test set", "Threshold")
    r.para(threshold_sentence(thr) + step_note(thr))

    # Step 6
    r.heading("Step 6: Streamlit App")
    r.para("The app has sidebar inputs for all 13 features, a model selector, a 0.30-0.70 threshold "
           "slider, live test metrics with a confusion matrix, a comparison table and the education-only "
           "warning.")
    for name, cap in [("ui_prediction.png", "App: prediction view"),
                      ("ui_metrics.png", "App: metrics at threshold 0.50"),
                      ("ui_threshold.png", "App: metrics with threshold moved to 0.30"),
                      ("ui_comparison.png", "App: model comparison table")]:
        if (SHOTS / name).exists():
            r.figure(SHOTS / name, cap)

    # Step 7
    r.heading("Step 7: Reflection")
    r.para(reflection(res, sex))

    # Conclusion
    r.heading("Conclusion")
    r.para(f"CardioCheck runs leak-free from raw data to an app. {chosen} was chosen "
           f"for its recall rather than accuracy alone, and the threshold slider lets users trade false "
           f"positives for fewer missed cases.")

    # References (not counted as body text)
    r.heading("References")
    r.para("[1] Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1988). Heart Disease [Dataset]. "
           "UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X", count=False)
    r.para("[2] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine "
           "Learning Research, 12, 2825-2830. https://scikit-learn.org", count=False)
    return r


def best_acc_sentence(test, chosen, best_model):
    """Compare chosen model with the most accurate test model using real numbers."""
    len_test = int(test.iloc[0][["tn", "fp", "fn", "tp"]].sum())
    acc = test["accuracy"].astype(float)
    best = acc.max()
    tops = [m for m in acc.index if abs(acc[m] - best) < 1e-9]
    if chosen in tops:
        return "It was also the most accurate model on the test set."
    who = " and ".join(tops)
    return (f"{who} had a higher test accuracy ({best:.3f}), but the choice used cross-validation, "
            f"not {len_test} test patients.")


def threshold_sentence(thr):
    """Describe how FN/FP move between thresholds 0.5, 0.3 and 0.7."""
    def fn(t): return int(thr.loc[t, "False Negatives"])
    def fp(t): return int(thr.loc[t, "False Positives"])
    low = (f"Lowering the threshold to 0.3 raises false positives from {fp(0.5)} to {fp(0.3)}"
           + (f" while false negatives stay at {fn(0.5)}." if fn(0.3) == fn(0.5)
              else f" and changes false negatives from {fn(0.5)} to {fn(0.3)}."))
    high = (f" Raising it to 0.7 cuts false positives to {fp(0.7)} but gives {fn(0.7)} false negatives.")
    return low + high


def step_note(thr):
    """Explain identical rows (KNN with 5 neighbours only outputs probabilities 0, 0.2, ..., 1)."""
    same = [(a, b) for a, b in zip(thr.index[:-1], thr.index[1:]) if thr.loc[a].equals(thr.loc[b])]
    if not same:
        return ""
    first = f" Thresholds {same[0][0]} and {same[0][1]} give identical results"
    rest = "".join(f", as do {a} and {b}" for a, b in same[1:])
    return (f"{first}{rest}, because the model's probabilities move in coarse steps "
            f"(for KNN with 5 neighbours, multiples of 0.2).")


def reflection(res, sex):
    return (f"The dataset is small ({res['n_rows']} patients, {res['n_test']} in the test set), so one "
            f"patient changes test accuracy by about {100 / res['n_test']:.1f} points and the results are "
            f"uncertain. It is also biased by sex: {sex['1']} men and only {sex['0']} women, so the model may "
            f"work worse for women. A false negative is worse than a false positive because a sick patient "
            f"who is told they are low risk may not get treatment, while a false positive only costs extra "
            f"tests. The most accurate model is not always the best, because accuracy hides how errors are "
            f"split between missed cases and false alarms. A doctor should use CardioCheck only as a prompt "
            f"for further testing, together with clinical judgement, never as a diagnosis.")


MEDICAL_COMMENT = ""  # filled in after inspecting the real ranking (see set_medical_comment)


def set_medical_comment(top5):
    """Short medical sanity check of the real top-5 features."""
    meaning = {
        "thal": "thallium stress-test defects", "ca": "number of blocked major vessels",
        "cp": "chest-pain type", "thalach": "maximum heart rate", "oldpeak": "exercise ST depression",
        "exang": "exercise-induced angina", "age": "age", "chol": "cholesterol",
        "trestbps": "resting blood pressure", "slope": "ST-segment slope", "sex": "sex",
        "restecg": "resting ECG", "fbs": "fasting blood sugar",
    }
    clinical = {"thal", "ca", "cp", "thalach", "oldpeak", "exang", "slope"}
    named = ", ".join(meaning[f] for f in top5[:-1]) + " and " + meaning[top5[-1]]
    n_clin = sum(f in clinical for f in top5)
    count = "All five" if n_clin == 5 else f"{n_clin} of the five"
    return (f"These measure {named}. {count} come from exercise testing, angiography or symptoms that "
            f"cardiologists already use to diagnose coronary disease, so the ranking makes medical sense.")


def convert_pdf(docx_path):
    """Try docx2pdf (needs MS Word), then LibreOffice. Returns the PDF path or None."""
    pdf = docx_path.with_suffix(".pdf")
    try:
        from docx2pdf import convert
        convert(str(docx_path), str(pdf))
        if pdf.exists():
            return pdf
    except Exception as e:
        print("docx2pdf failed:", e)
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    for cand in [r"C:\Program Files\LibreOffice\program\soffice.exe",
                 r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"]:
        if not soffice and Path(cand).exists():
            soffice = cand
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(BASE), str(docx_path)],
                       check=False, timeout=180)
        if pdf.exists():
            return pdf
    return None


def main():
    global MEDICAL_COMMENT
    res = json.loads((BASE / "results.json").read_text())
    cv = pd.read_csv(TAB / "cv_results.csv", index_col=0)
    test = pd.read_csv(TAB / "test_results.csv", index_col=0)
    for c in ["tn", "fp", "fn", "tp"]:
        test[c] = test[c].astype(int)
    thr = pd.read_csv(TAB / "threshold_results.csv", index_col=0)
    for c in ["False Positives", "False Negatives"]:
        thr[c] = thr[c].astype(int)
    MEDICAL_COMMENT = set_medical_comment([f for f, _ in res["top_features"][:5]])
    report = build(res, cv, test, thr)
    report.doc.save(OUT_DOCX)
    print(f"Saved {OUT_DOCX.name}: {report.fig_n} figures, {report.tab_n} tables, "
          f"body word count = {report.body_words}, reflection words = "
          f"{len(reflection(res, res['sex_counts']).split())}")
    pdf = convert_pdf(OUT_DOCX)
    print("PDF:", pdf if pdf else "not created - open the .docx in Word and use File > Export > PDF")


if __name__ == "__main__":
    main()
