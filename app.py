from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
# Training ke time ki encoding (scaler ke mean/std se match ki gayi)
STUDENT_TYPES = {"School": 0, "College": 1, "Working student": 2}

st.set_page_config(page_title="Student Stress Check", page_icon="🎓")


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "student_stress_model.pkl")
    scaler = joblib.load(BASE / "scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()

st.title("Student Stress Check")
st.write("Apni daily routine bhariye aur dekhiye model ke hisaab se stress ka chance kitna hai.")

with st.form("inputs"):
    student_type = st.radio("Student type", list(STUDENT_TYPES), horizontal=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Daily routine")
        sleep = st.slider("Sleep (hours/day)", 0.0, 12.0, 6.5, 0.5)
        study = st.slider("Study (hours/day)", 0.0, 16.0, 4.5, 0.5)
        social = st.slider("Social media (hours/day)", 0.0, 12.0, 3.5, 0.5)
    with right:
        st.subheader("College / school life")
        attendance = st.slider("Attendance (%)", 0, 100, 80)
        pressure = st.slider("Exam pressure (1 = kam, 10 = bahut)", 1, 10, 5)
        support = st.slider("Family support (1 = kam, 10 = bahut)", 1, 10, 6)
    submitted = st.form_submit_button("Check stress", type="primary", use_container_width=True)

if submitted:
    if sleep + study + social > 24:
        st.error("Sleep, study aur social media ka total 24 ghante se zyada hai. Values theek karein.")
        st.stop()

    # Column names aur order training jaisa hi hona chahiye
    row = pd.DataFrame(
        [[STUDENT_TYPES[student_type], sleep, study, social, attendance, pressure, support]],
        columns=scaler.feature_names_in_,
    )
    scaled = scaler.transform(row)
    if hasattr(model, "feature_names_in_"):
        scaled = pd.DataFrame(scaled, columns=model.feature_names_in_)

    probability = model.predict_proba(scaled)[0, 1]

    if model.predict(scaled)[0] == 1:
        st.error("Model ke hisaab se: stress hone ke chances zyada hain.")
    else:
        st.success("Model ke hisaab se: stress hone ke chances kam hain.")

    st.metric("Stress probability", f"{probability:.0%}")
    st.progress(float(probability))

st.caption("Yeh ek ML model ka andaza hai, medical diagnosis nahi. "
           "Agar pareshani lag rahi hai to counsellor ya kisi bharose wale insaan se baat karein.")
