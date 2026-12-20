"""Predict final grades and pass probabilities for multiple subjects."""

from __future__ import annotations

import json
from io import BytesIO

import pandas as pd
import streamlit as st

from src.constants import PASS_THRESHOLD
from src.subject_prediction import (
    CATEGORIES,
    EDUCATION_DIFFICULTY,
    RECORD_COLUMNS,
    SUBJECTS,
    bundled_records,
    estimate_from_grades,
    predict_with_difficulty,
    read_subject_csv,
    study_gap,
    study_target,
    train_subject_models,
    understanding_penalty,
)
from src.train_demo_subjects import MODEL_PATH, train_demo_models
from src.utils import PROJECT_ROOT, load_joblib

st.set_page_config(page_title="Student Marks Predictor", layout="wide")


@st.cache_resource
def load_default_models():
    """Prefer historical models and fill missing subjects with demo models."""
    historical = train_subject_models(bundled_records())
    demo = load_joblib(MODEL_PATH) if MODEL_PATH.exists() else train_demo_models()
    return {**demo, **historical}


title_col, advanced_col, about_col = st.columns([6, 1.5, 1.5], vertical_alignment="center")
with title_col:
    st.title("Student Marks Predictor")
with about_col:
    with st.popover("About the creator"):
        st.subheader("Creator information")
        try:
            creator = json.loads((PROJECT_ROOT / "creator_info.json").read_text(encoding="utf-8"))
            labels = {"name": "Name", "location": "From", "college": "College", "year": "Year"}
            details = [(label, creator.get(key, "")) for key, label in labels.items()]
            details = [(label, value) for label, value in details if isinstance(value, str) and value.strip()]
            if details:
                for label, value in details:
                    st.text(f"{label}: {value}")
            else:
                st.caption("Creator details have not been added yet.")
        except (OSError, ValueError, AttributeError):
            st.caption("Creator details are currently unavailable.")
st.caption("Estimate a final grade and pass/fail probability for each selected subject.")
st.caption(f"Minimum passing mark: {PASS_THRESHOLD:g}/100. Scores below this mark fail.")

try:
    models = dict(load_default_models())
except (ValueError, OSError) as exc:
    st.error(f"Could not load subject models. {exc}")
    st.stop()

with advanced_col:
    with st.popover("Advanced settings"):
        st.subheader("Train subject models")
        st.write("Upload historical records to train the listed subjects for this session.")
        template = pd.DataFrame(columns=RECORD_COLUMNS).to_csv(index=False)
        st.download_button("Download CSV template", template, "subject_records.csv", "text/csv")
        with st.expander("CSV requirements"):
            st.write("Use the template columns. Provide at least 20 records per subject, including 5 passes and 5 fails.")
            st.write("Final scores use 0–100. Period grades use 0–20.")
            st.write("Categorical values")
            for column, values in CATEGORIES.items():
                st.text(f"{column}: {', '.join(values)}")
        upload = st.file_uploader("Historical subject records", type=["csv"])
        if upload is not None:
            import hashlib

            content = upload.getvalue()
            digest = hashlib.sha256(content).hexdigest()
            if st.button("Train uploaded subjects"):
                try:
                    extra = read_subject_csv(BytesIO(content))
                    with st.spinner("Training subject models"):
                        trained = train_subject_models(extra)
                    st.session_state["uploaded_models"] = trained
                    st.session_state["upload_digest"] = digest
                    st.success("Subject models trained.")
                except (ValueError, OSError, pd.errors.ParserError) as exc:
                    st.error(str(exc))
            if st.session_state.get("upload_digest") == digest:
                models.update(st.session_state["uploaded_models"])

st.subheader("Student details")
left, right = st.columns(2)
with left:
    age = st.number_input("Age", min_value=10, max_value=25, value=17)
    gender = st.selectbox("Gender", CATEGORIES["gender"])
with right:
    internet_access = st.selectbox("Internet access at home", CATEGORIES["internet_access"])

level_col, year_col = st.columns(2)
with level_col:
    education_level = st.selectbox("Education level", list(EDUCATION_DIFFICULTY), key="education_level")
with year_col:
    education_year = st.selectbox(
        "Standard / year", list(EDUCATION_DIFFICULTY[education_level]), key=f"year_{education_level}"
    )
use_difficulty = st.checkbox("Apply assumed education difficulty", value=True)
adjustment = EDUCATION_DIFFICULTY[education_level][education_year] if use_difficulty else 0
if use_difficulty:
    st.caption(
        f"Difficulty scenario: subtract {adjustment} points from the baseline estimate. "
        "These assumed adjustments are illustrative and have not been validated on students."
    )

available_subjects = list(dict.fromkeys([*SUBJECTS, *models]))
subjects = st.multiselect(
    "Subjects to predict", available_subjects, default=SUBJECTS, format_func=str.title
)
if not subjects:
    st.info("Select at least one subject.")
    st.stop()

inputs = {}
untrained = [subject for subject in subjects if subject not in models]
if untrained:
    st.info(
        "These subjects will use an illustrative estimate from the two entered grades: "
        + ", ".join(subject.title() for subject in untrained)
        + ". No historical records are required."
    )
    st.caption(
        "All subjects have the same input fields. For grade-based estimates, only the two "
        "period grades affect the result. The other fields are used by trained models."
    )
    uncertainty = st.slider(
        "Assumed final-grade uncertainty (points out of 100)",
        min_value=5, max_value=25, value=10,
        help="The assumed standard deviation. Higher values move probabilities closer to 50%.",
    )
with st.form("subject_predictions"):
    st.subheader("Subject details")
    for subject in subjects:
        with st.expander(subject.title(), expanded=True):
            a, b, c = st.columns(3)
            with a:
                period1 = st.number_input("First period grade (0–20)", 0.0, 20.0, 12.0, 0.5, key=f"{subject}_g1")
                period2 = st.number_input("Second period grade (0–20)", 0.0, 20.0, 12.0, 0.5, key=f"{subject}_g2")
            with b:
                absences = st.number_input("Recorded absences", 0, 93, 0, key=f"{subject}_abs")
                study_time = st.selectbox("Weekly study time", CATEGORIES["study_time"], index=1, key=f"{subject}_study")
            with c:
                past_failures = st.selectbox("Past course failures", range(5), key=f"{subject}_fail")
                school_support = st.selectbox("School support", ["no", "yes"], key=f"{subject}_school")
                paid_classes = st.selectbox("Paid extra classes", ["no", "yes"], key=f"{subject}_paid")
            understanding = st.slider(
                "Lecture understanding (%)", 0, 100, 70, 5,
                key=f"{subject}_understanding",
                help="How much of the lecture did the student understand?",
            )
            inputs[subject] = {
                "age": age, "gender": gender, "internet_access": internet_access,
                "lecture_understanding": understanding, "period1_grade": period1,
                "period2_grade": period2, "absences": absences, "study_time": study_time,
                "past_failures": past_failures, "school_support": school_support,
                "paid_classes": paid_classes,
            }
    submitted = st.form_submit_button("Predict selected subjects")

if submitted:
    rows = []
    for subject in subjects:
        features = inputs[subject]
        understanding = features["lecture_understanding"]
        target_hours = study_target(understanding)
        gap_hours = study_gap(understanding, features["study_time"])
        subject_adjustment = adjustment + understanding_penalty(understanding, features["study_time"])
        study_info = {
            "Study target (h/week)": f"{target_hours:.1f}",
            "Study gap (h/week)": f"{gap_hours:.1f}",
        }
        if subject not in models:
            outcome, probability, score = estimate_from_grades(
                features["period1_grade"], features["period2_grade"], uncertainty, subject_adjustment
            )
            rows.append({
                "Subject": subject.title(), "Predicted result": outcome,
                "Pass probability": f"{probability:.1%}",
                "Fail probability": f"{1 - probability:.1%}",
                "Estimated grade": f"{score:.1f}/100", "Method": "Illustrative estimate",
                **study_info,
            })
            continue
        # Study time is handled by the gap adjustment, using a fixed baseline
        # category to avoid counting it twice in this scenario.
        baseline_features = {**features, "study_time": "2-5 hours/week"}
        outcome, probability, score = predict_with_difficulty(
            models[subject], baseline_features, subject_adjustment
        )
        rows.append({
            "Subject": subject.title(), "Predicted result": outcome,
            "Pass probability": f"{probability:.1%}",
            "Fail probability": f"{1 - probability:.1%}",
            "Estimated grade": f"{score:.1f}/100",
            **study_info,
            "Method": (
                ("Difficulty + understanding + study" if use_difficulty else "Understanding + study")
                + (" (synthetic)" if models[subject].data_source == "synthetic"
                   else " (historical baseline)")
            ),
        })
    st.subheader("Prediction results")
    st.caption(f"Student education: {education_level}, {education_year}")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"Passing requires at least {PASS_THRESHOLD:g}/100.")
    st.caption(
        "Lower lecture understanding increases the assumed home-study target. "
        "Study below that target reduces the estimate by up to 10 points. "
        "These assumptions have not been validated on student results."
    )
    if untrained:
        st.caption(
            "Illustrative estimates use the average of the two grades and an assumed normal "
            "distribution. These probabilities have not been validated against actual results."
        )

with st.expander("Model information"):
    st.write("Each trained subject has its own calibrated classifier and grade model.")
    st.caption("Synthetic holdout metrics measure performance on simulated records only.")
    st.dataframe(pd.DataFrame([
        {"Subject": name.title(),
         "Records": models[name].records if name in models else 0,
         "Holdout accuracy": f"{models[name].test_accuracy:.1%}" if name in models else "—",
         "Brier score": round(models[name].test_brier, 3) if name in models else None,
         "Status": (
             "Synthetic model" if models[name].data_source == "synthetic" else "Historical model"
         ) if name in models else "Grade-based estimate"}
        for name in available_subjects
    ]), hide_index=True)
