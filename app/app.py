"""Student Dropout Risk: early-warning app (uses data up to the end of semester 1)."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.features import NOMINAL, BINARY, add_early_features  # noqa: E402

st.set_page_config(page_title="Student Dropout Risk", page_icon="🎓", layout="wide")

# Course codes from the UCI dataset documentation (verify against the variable table)
COURSES = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

# Columns a batch file must contain; everything else falls back to typical values
KEY = [
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Age at enrollment",
    "Course",
    "Admission grade",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (evaluations)",
]


@st.cache_resource
def load_assets():
    bundle = joblib.load(ROOT / "models" / "dropout_model.pkl")
    with open(ROOT / "models" / "app_defaults.json") as f:
        meta = json.load(f)
    pipe = bundle["pipeline"]
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    return pipe, float(bundle["threshold"]), list(bundle["features"]), meta, explainer, names


PIPE, THR, FEATURES, META, EXPLAINER, NAMES = load_assets()
DEFAULTS = META["defaults"]
RAW = META["raw_features"]


def band(score):
    if score >= THR:
        return "High"
    if score >= THR * 0.5:
        return "Medium"
    return "Low"


def course_label(code):
    return f"{code} - {COURSES.get(code, 'Course')}"


def explain_one(df_feat):
    """SHAP explanation for the single row in df_feat (already has engineered features)."""
    xt = np.asarray(PIPE.named_steps["prep"].transform(df_feat[FEATURES]), dtype=float)
    exp = EXPLAINER(pd.DataFrame(xt, columns=NAMES))
    vals, base = exp.values, np.asarray(exp.base_values)
    if vals.ndim == 3:
        vals, base = vals[:, :, 1], base[:, 1]
    disp = xt[0].copy()
    for i, n in enumerate(NAMES):          # show real values instead of scaled ones
        if n in df_feat.columns:
            disp[i] = float(df_feat[n].iloc[0])
    return shap.Explanation(values=vals[0], base_values=float(np.ravel(base)[0]),
                            data=disp, feature_names=NAMES)


def single_student_page():
    st.header("Single student")
    st.write("Enter what is known at the end of the first semester. Other details are set "
             "to typical values from the training data.")

    adm_default = float(min(max(DEFAULTS.get("Admission grade", 125.0), 95.0), 190.0))

    with st.form("student"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Finance")
            fees = st.selectbox("Tuition fees up to date?", ["Yes", "No"])
            debtor = st.selectbox("Outstanding debt?", ["No", "Yes"])
            scholarship = st.selectbox("Scholarship holder?", ["No", "Yes"])
        with c2:
            st.subheader("Background")
            age = st.slider("Age at enrollment", 17, 70, 20)
            default_course = int(DEFAULTS.get("Course", META["course_codes"][0]))
            course_index = (META["course_codes"].index(default_course)
                            if default_course in META["course_codes"] else 0)
            course = st.selectbox("Course", META["course_codes"], index=course_index,
                                  format_func=course_label)
            admission = st.slider("Admission grade", 95.0, 190.0, adm_default)
        with c3:
            st.subheader("1st semester")
            enrolled = st.number_input("Units enrolled", 0, 26, 6)
            approved = st.number_input("Units approved", 0, 26, 5)
            evaluations = st.number_input("Units evaluated", 0, 45, 8)
            grade = st.slider("Average grade (0-20)", 0.0, 20.0, 12.0)
        submitted = st.form_submit_button("Predict risk", type="primary")

    if not submitted:
        return
    if approved > enrolled:
        st.warning("Approved units are higher than enrolled units. Check the inputs.")

    row = dict(DEFAULTS)
    row.update({
        "Tuition fees up to date": int(fees == "Yes"),
        "Debtor": int(debtor == "Yes"),
        "Scholarship holder": int(scholarship == "Yes"),
        "Age at enrollment": age,
        "Course": int(course),
        "Admission grade": admission,
        "Curricular units 1st sem (enrolled)": enrolled,
        "Curricular units 1st sem (approved)": approved,
        "Curricular units 1st sem (grade)": grade,
        "Curricular units 1st sem (evaluations)": evaluations,
    })
    df_feat = add_early_features(pd.DataFrame([row]))
    score = float(PIPE.predict_proba(df_feat[FEATURES])[0, 1])
    level = band(score)

    left, right = st.columns([1, 2])
    left.metric("Risk score", f"{score:.2f}", help=f"Students at or above {THR:.2f} are flagged.")
    if level == "High":
        right.error(f"High risk: above the flag threshold ({THR:.2f}). "
                    "Suggest a counsellor follow-up.")
    elif level == "Medium":
        right.warning("Medium risk: below the flag threshold, but worth monitoring.")
    else:
        right.success("Low risk.")

    e = explain_one(df_feat)
    st.subheader("Why this score?")
    for i in np.argsort(-np.abs(e.values))[:3]:
        direction = "raises" if e.values[i] > 0 else "lowers"
        st.write(f"- **{e.feature_names[i]}** = {e.data[i]:.4g}: {direction} the risk")

    shap.plots.waterfall(e, max_display=10, show=False)
    fig = plt.gcf()
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.caption("Red bars push the risk score up and blue bars push it down (log-odds scale). "
               "The score is a ranking tool, not a probability of dropping out.")


def batch_page():
    st.header("Batch upload")
    st.write("Upload a CSV with one row per student. Required columns: "
             + ", ".join(f"`{c}`" for c in KEY) + ". Other columns are optional.")

    sample_path = ROOT / "app" / "sample_students.csv"
    if sample_path.exists():
        st.download_button("Download a sample file", sample_path.read_bytes(),
                           "sample_students.csv", "text/csv")

    up = st.file_uploader("Upload CSV", type="csv")
    if up is None:
        return

    orig = pd.read_csv(up, sep=None, engine="python", encoding="utf-8-sig")
    orig.columns = orig.columns.str.strip()

    missing = [c for c in KEY if c not in orig.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    df = orig.copy()
    filled = [c for c in RAW if c not in df.columns]
    for c in RAW:
        if c not in df.columns:
            df[c] = DEFAULTS[c]
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(DEFAULTS[c])
        if c in NOMINAL or c in BINARY:
            df[c] = df[c].round().astype(int)
    if filled:
        st.info(f"{len(filled)} optional columns were not in the file and were set to typical values.")

    df = add_early_features(df)
    scores = PIPE.predict_proba(df[FEATURES])[:, 1]

    out = orig.copy()
    out.insert(0, "flagged", scores >= THR)
    out.insert(0, "risk_band", [band(s) for s in scores])
    out.insert(0, "risk_score", scores.round(3))
    out = out.sort_values("risk_score", ascending=False).reset_index(drop=True)

    n, flagged = len(out), int(out["flagged"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Students", n)
    c2.metric("Flagged", flagged)
    c3.metric("Share flagged", f"{flagged / n:.0%}")

    st.dataframe(out, use_container_width=True)
    st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8"),
                       "dropout_risk_results.csv", "text/csv")


def about_page():
    st.header("About this tool")
    st.markdown(f"""
This is an **early-warning model**. It uses admission, background, finance and first-semester
data (30 features), so counsellors can act before the second semester.

**Model:** LightGBM with class weights. Gender is deliberately not used.
**Threshold:** students scoring {THR:.2f} or higher are flagged. It was chosen on training data
to reach about 85% recall.
**Test results (885 students):** recall 0.86, precision 0.68, ROC-AUC 0.91, PR-AUC 0.88.

**Limitations**
- Trained on data from one institution; associations, not causes.
- Risk scores are not calibrated probabilities.
- Error rates differ by age group, and a student who is not flagged is not necessarily safe.
- Use the output to offer support, never as a judgement about a student.
""")


page = st.sidebar.radio("Page", ["Single student", "Batch upload", "About"])
st.sidebar.caption(f"Flag threshold: {THR:.2f}")
st.title("🎓 Student Dropout Risk")
if page == "Single student":
    single_student_page()
elif page == "Batch upload":
    batch_page()
else:
    about_page()