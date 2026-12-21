import json
from pathlib import Path
import pickle
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "rf_model.pkl"
FEATURE_PATH = BASE_DIR / "model" / "feature_columns.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"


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


@st.cache_resource
def load_model():

    model_bundle = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    return model_bundle, feature_columns, metrics


def prepare_input(data, feature_columns):

    data = data.drop(
        columns=["Status", "target"],
        errors="ignore",
    )

    data = pd.get_dummies(
        data,
        columns=["Course", "Marital_status", "Application_mode"],
        dtype=int,
    )

    return data.reindex(columns=feature_columns, fill_value=0)


try:
    model_bundle, feature_columns, metrics = load_model()

except FileNotFoundError as error:
    st.error(f"File tidak ditemukan: {error.filename}")
    st.stop()


model = model_bundle["model"]
threshold = float(model_bundle.get("threshold", metrics.get("threshold", 0.46)))
defaults = model_bundle["raw_defaults"]


# Main page
st.title("🎓 Jaya Jaya Institut")
st.subheader("Prediksi Status Mahasiswa")
st.write("Prediksi status akhir mahasiswa berdasarkan data akademik dan demografis.")

# Input form
with st.form("prediction_form"):

    st.markdown("### Informasi Mahasiswa")

    c1, c2, c3 = st.columns(3)

    course = c1.selectbox(
        "Program Studi",
        list(COURSES),
        format_func=lambda x: COURSES[x],
        index=list(COURSES).index(9119),
    )

    age = c2.number_input("Usia saat masuk", 16, 70, 20)

    gender = c3.selectbox(
        "Gender",
        [0, 1],
        format_func=lambda x: "Perempuan" if x == 0 else "Laki-laki",
    )

    st.markdown("### Informasi Finansial")

    c1, c2, c3 = st.columns(3)

    debtor = c1.selectbox(
        "Memiliki tunggakan?",
        [0, 1],
        format_func=lambda x: "Tidak" if x == 0 else "Ya",
    )

    tuition = c2.selectbox(
        "Pembayaran UKT tepat waktu?",
        [1, 0],
        format_func=lambda x: "Ya" if x == 1 else "Tidak",
    )

    scholarship = c3.selectbox(
        "Penerima beasiswa?",
        [0, 1],
        format_func=lambda x: "Tidak" if x == 0 else "Ya",
    )

    c1, c2 = st.columns(2)

    admission_grade = c1.number_input(
        "Nilai masuk",
        0.0, 200.0,
        float(defaults["Admission_grade"]),
    )

    previous_grade = c2.number_input(
        "Nilai kualifikasi sebelumnya",
        0.0, 200.0,
        float(defaults["Previous_qualification_grade"]),
    )

    st.markdown("### Akademik Semester 1")

    c1, c2, c3, c4, c5 = st.columns(5)

    enrolled_1 = c1.number_input("MK diambil", 0, 30, 6, key="e1")
    evaluations_1 = c2.number_input("Jumlah evaluasi", 0, 50, 8, key="ev1")
    approved_1 = c3.number_input("MK lulus", 0, 30, 5, key="a1")
    grade_1 = c4.number_input("Nilai rata-rata", 0.0, 20.0, 12.0, key="g1")
    without_eval_1 = c5.number_input("Tanpa evaluasi", 0, 20, 0, key="w1")

    st.markdown("### Akademik Semester 2")

    c1, c2, c3, c4, c5 = st.columns(5)

    enrolled_2 = c1.number_input("MK diambil", 0, 30, 6, key="e2")
    evaluations_2 = c2.number_input("Jumlah evaluasi", 0, 50, 8, key="ev2")
    approved_2 = c3.number_input("MK lulus", 0, 30, 5, key="a2")
    grade_2 = c4.number_input("Nilai rata-rata", 0.0, 20.0, 12.0, key="g2")
    without_eval_2 = c5.number_input("Tanpa evaluasi", 0, 20, 0, key="w2")

    submitted = st.form_submit_button(
        "Prediksi Status",
        type="primary",
        use_container_width=True,
    )


# Prediction
if submitted:

    student = defaults.copy()

    student.update({
        "Course": course,
        "Age_at_enrollment": age,
        "Gender": gender,
        "Debtor": debtor,
        "Tuition_fees_up_to_date": tuition,
        "Scholarship_holder": scholarship,
        "Admission_grade": admission_grade,
        "Previous_qualification_grade": previous_grade,

        "Curricular_units_1st_sem_enrolled": enrolled_1,
        "Curricular_units_1st_sem_evaluations": evaluations_1,
        "Curricular_units_1st_sem_approved": approved_1,
        "Curricular_units_1st_sem_grade": grade_1,
        "Curricular_units_1st_sem_without_evaluations": without_eval_1,

        "Curricular_units_2nd_sem_enrolled": enrolled_2,
        "Curricular_units_2nd_sem_evaluations": evaluations_2,
        "Curricular_units_2nd_sem_approved": approved_2,
        "Curricular_units_2nd_sem_grade": grade_2,
        "Curricular_units_2nd_sem_without_evaluations": without_eval_2,
    })

    input_data = prepare_input(
        pd.DataFrame([student]),
        feature_columns,
    )

    probability = model.predict_proba(input_data)[0, 1]
    prediction = int(probability >= threshold)

    st.markdown("### Hasil Prediksi")

    if prediction == 1:
        st.error("Status Mahasiswa: DROPOUT")
    else:
        st.success("Status Mahasiswa: GRADUATE")
