import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Jaya Jaya Institut | Student Dropout",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data.csv"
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

COLORS = {
    "Dropout": "#e76f51",
    "Graduate": "#2a9d8f",
    "Enrolled": "#8d99ae",
}


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()
    data["Program Studi"] = data["Course"].map(COURSES).fillna("Lainnya")
    data["Gender"] = data["Gender"].map({0: "Perempuan", 1: "Laki-laki"})
    return data


@st.cache_resource
def load_model_files():
    model_bundle = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    return model_bundle, feature_columns, metrics


def prepare_input(raw_data, feature_columns):
    data = raw_data.copy()
    data = data.drop(columns=["Status", "target"], errors="ignore")

    data = pd.get_dummies(
        data,
        columns=["Course", "Marital_status", "Application_mode"],
        dtype=int,
    )

    return data.reindex(columns=feature_columns, fill_value=0)

try:
    df = load_data()
    model_bundle, feature_columns, metrics = load_model_files()
except FileNotFoundError as error:
    st.error(f"File tidak ditemukan: {error.filename}")
    st.info(
        "Pastikan data.csv berada di folder utama dan tiga file model "
        "berada di dalam folder model/."
    )
    st.stop()

model = model_bundle["model"]
threshold = float(model_bundle.get("threshold", metrics.get("threshold", 0.46)))
defaults = model_bundle["raw_defaults"]

st.sidebar.title("Jaya Jaya Institut")
page = st.sidebar.radio(
    "Menu",
    ["Dashboard", "Prediksi Mahasiswa", "Tentang Model"],
)
st.sidebar.caption("Student Dropout Analysis")

if page == "Dashboard":
    st.title("Dashboard Mahasiswa")
    st.write("Ringkasan data mahasiswa berdasarkan status akademik.")

    st.sidebar.subheader("Filter")
    course_options = sorted(df["Program Studi"].dropna().unique())
    selected_courses = st.sidebar.multiselect("Program studi", course_options)
    gender_options = ["Laki-laki", "Perempuan"]
    selected_genders = st.sidebar.multiselect("Gender", gender_options)

    min_age = int(df["Age_at_enrollment"].min())
    max_age = int(df["Age_at_enrollment"].max())
    age_range = st.sidebar.slider(
        "Usia saat masuk",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age),
    )

    filtered = df[df["Age_at_enrollment"].between(*age_range)].copy()

    if selected_courses:
        filtered = filtered[filtered["Program Studi"].isin(selected_courses)]
    if selected_genders:
        filtered = filtered[filtered["Gender"].isin(selected_genders)]

    if filtered.empty:
        st.warning("Tidak ada data untuk filter yang dipilih.")
        st.stop()

    labeled = filtered[filtered["Status"].isin(["Dropout", "Graduate"])]
    dropout_rate = (
        (labeled["Status"] == "Dropout").mean() * 100
        if not labeled.empty
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total mahasiswa", f"{len(filtered):,}")
    c2.metric("Tingkat dropout*", f"{dropout_rate:.1f}%")
    c3.metric("Graduate", f"{(filtered['Status'] == 'Graduate').sum():,}")
    c4.metric("Enrolled", f"{(filtered['Status'] == 'Enrolled').sum():,}")

    st.caption("*Tingkat dropout dihitung dari mahasiswa berstatus Dropout atau Graduate.")

    left, right = st.columns(2)

    status_count = (
        filtered["Status"]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Jumlah")
    )
    left.plotly_chart(
        px.pie(
            status_count,
            names="Status",
            values="Jumlah",
            hole=0.45,
            title="Komposisi status mahasiswa",
            color="Status",
            color_discrete_map=COLORS,
        ),
        use_container_width=True,
    )

    if not labeled.empty:
        course_rate = (
            labeled.groupby("Program Studi")["Status"]
            .apply(lambda values: (values == "Dropout").mean() * 100)
            .reset_index(name="Persentase Dropout")
            .sort_values("Persentase Dropout")
        )
        right.plotly_chart(
            px.bar(
                course_rate,
                x="Persentase Dropout",
                y="Program Studi",
                orientation="h",
                title="Persentase dropout per program studi",
                color_discrete_sequence=[COLORS["Dropout"]],
            ),
            use_container_width=True,
        )

        st.subheader("Faktor yang berkaitan dengan dropout")
        factor_cols = st.columns(3)
        factors = [
            ("Debtor", "Status tunggakan"),
            ("Tuition_fees_up_to_date", "Pembayaran UKT"),
            ("Scholarship_holder", "Penerima beasiswa"),
        ]

        for col, (field, title) in zip(factor_cols, factors):
            chart_data = (
                labeled.groupby(field)["Status"]
                .apply(lambda values: (values == "Dropout").mean() * 100)
                .reset_index(name="Persentase Dropout")
            )
            chart_data[field] = chart_data[field].map(
                {0: "Tidak", 1: "Ya"}
            ).fillna(chart_data[field].astype(str))
            col.plotly_chart(
                px.bar(
                    chart_data,
                    x=field,
                    y="Persentase Dropout",
                    title=title,
                    text=chart_data["Persentase Dropout"].round(1),
                    color_discrete_sequence=[COLORS["Dropout"]],
                ),
                use_container_width=True,
            )

        st.subheader("Jumlah mata kuliah yang lulus")
        academic = labeled.melt(
            id_vars="Status",
            value_vars=[
                "Curricular_units_1st_sem_approved",
                "Curricular_units_2nd_sem_approved",
            ],
            var_name="Semester",
            value_name="Mata kuliah lulus",
        )
        academic["Semester"] = academic["Semester"].map(
            {
                "Curricular_units_1st_sem_approved": "Semester 1",
                "Curricular_units_2nd_sem_approved": "Semester 2",
            }
        )
        st.plotly_chart(
            px.box(
                academic,
                x="Semester",
                y="Mata kuliah lulus",
                color="Status",
                title="Perbandingan mata kuliah lulus berdasarkan status",
                color_discrete_map=COLORS,
            ),
            use_container_width=True,
        )


elif page == "Prediksi Mahasiswa":
    st.title("Prediksi Risiko Dropout")
    st.write(
        "Masukkan informasi mahasiswa untuk memperkirakan kemungkinan "
        "mahasiswa berstatus Enrolled mengalami dropout."
    )
    st.caption(
        "Kolom yang tidak tersedia pada formulir akan menggunakan nilai "
        "default dari data training."
    )

    with st.form("prediction_form"):
        st.subheader("Informasi mahasiswa")
        c1, c2, c3 = st.columns(3)

        course = c1.selectbox(
            "Program studi",
            options=list(COURSES),
            format_func=lambda value: COURSES[value],
            index=list(COURSES).index(9119),
        )
        age = c2.number_input("Usia saat masuk", 16, 70, 20)
        gender = c3.selectbox(
            "Gender",
            options=[0, 1],
            format_func=lambda value: "Perempuan" if value == 0 else "Laki-laki",
        )

        c1, c2, c3 = st.columns(3)
        debtor = c1.selectbox(
            "Memiliki tunggakan?",
            [0, 1],
            format_func=lambda value: "Tidak" if value == 0 else "Ya",
        )
        tuition = c2.selectbox(
            "Pembayaran UKT tepat waktu?",
            [1, 0],
            format_func=lambda value: "Ya" if value == 1 else "Tidak",
        )
        scholarship = c3.selectbox(
            "Penerima beasiswa?",
            [0, 1],
            format_func=lambda value: "Tidak" if value == 0 else "Ya",
        )

        c1, c2 = st.columns(2)
        admission_grade = c1.number_input(
            "Nilai masuk",
            min_value=0.0,
            max_value=200.0,
            value=float(defaults["Admission_grade"]),
        )
        previous_grade = c2.number_input(
            "Nilai kualifikasi sebelumnya",
            min_value=0.0,
            max_value=200.0,
            value=float(defaults["Previous_qualification_grade"]),
        )

        st.subheader("Data akademik semester 1")
        c1, c2, c3, c4, c5 = st.columns(5)
        enrolled_1 = c1.number_input("MK diambil", 0, 30, 6, key="enrolled_1")
        evaluations_1 = c2.number_input("Jumlah evaluasi", 0, 50, 8, key="evaluations_1")
        approved_1 = c3.number_input("MK lulus", 0, 30, 5, key="approved_1")
        grade_1 = c4.number_input("Nilai rata-rata", 0.0, 20.0, 12.0, key="grade_1")
        without_eval_1 = c5.number_input("Tanpa evaluasi", 0, 20, 0, key="without_eval_1")

        st.subheader("Data akademik semester 2")
        c1, c2, c3, c4, c5 = st.columns(5)
        enrolled_2 = c1.number_input("MK diambil", 0, 30, 6, key="enrolled_2")
        evaluations_2 = c2.number_input("Jumlah evaluasi", 0, 50, 8, key="evaluations_2")
        approved_2 = c3.number_input("MK lulus", 0, 30, 5, key="approved_2")
        grade_2 = c4.number_input("Nilai rata-rata", 0.0, 20.0, 12.0, key="grade_2")
        without_eval_2 = c5.number_input("Tanpa evaluasi", 0, 20, 0, key="without_eval_2")

        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        student = defaults.copy()
        student.update(
            {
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
            }
        )

        input_data = prepare_input(pd.DataFrame([student]), feature_columns)
        probability = float(model.predict_proba(input_data)[0, 1])
        risk = (
            "Tinggi"
            if probability >= threshold
            else "Sedang"
            if probability >= threshold / 2
            else "Rendah"
        )

        st.subheader("Hasil prediksi")
        c1, c2 = st.columns(2)
        c1.metric("Probabilitas dropout", f"{probability:.1%}")
        c2.metric("Kategori risiko", risk)

        if risk == "Tinggi":
            st.error(
                "Mahasiswa memiliki indikasi risiko dropout yang tinggi. "
                "Pertimbangkan pendampingan akademik dan pemeriksaan kendala finansial."
            )
        elif risk == "Sedang":
            st.warning(
                "Mahasiswa perlu dipantau. Perhatikan perkembangan akademik "
                "dan status pembayaran."
            )
        else:
            st.success(
                "Model memperkirakan risiko dropout relatif rendah. "
                "Pemantauan akademik tetap perlu dilakukan."
            )

        st.caption(
            f"Ambang prediksi (threshold): {threshold:.2f}. "
            "Hasil ini merupakan estimasi model, bukan keputusan final."
        )




