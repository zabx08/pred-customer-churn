
import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Memuat model dan threshold
@st.cache_resource
def muat_model():
    model = joblib.load("models/model_churn.pkl")
    threshold = joblib.load("models/threshold_churn.pkl")
    return model, threshold

model, threshold = muat_model()

# Judul aplikasi
st.title("Customer Churn Prediction")
st.write(
    "Aplikasi untuk memprediksi kemungkinan pelanggan "
    "berhenti berlangganan."
)

st.divider()

# Form input pelanggan
with st.form("form_pelanggan"):

    st.subheader("Customer Information")

    kolom1, kolom2, kolom3 = st.columns(3)

    with kolom1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
            help="Jenis kelamin pelanggan."
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            help="Menunjukkan apakah pelanggan berusia 65 tahun atau lebih. 0 = Tidak, 1 = Ya."
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"],
            help="Menunjukkan apakah pelanggan memiliki pasangan."
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"],
            help="Menunjukkan apakah pelanggan memiliki tanggungan, seperti anak atau anggota keluarga."
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12,
            help="Lama waktu pelanggan telah menggunakan layanan dalam satuan bulan."
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"],
            help="Menunjukkan apakah pelanggan menggunakan layanan telepon."
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"],
            help="Menunjukkan apakah pelanggan menggunakan lebih dari satu saluran telepon. No phone service berarti tidak berlangganan layanan telepon."
        )

    with kolom2:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
            help="Jenis layanan internet yang digunakan pelanggan: DSL, Fiber optic, atau tidak menggunakan layanan internet."
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"],
            help="Menunjukkan apakah pelanggan berlangganan layanan keamanan internet."
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"],
            help="Menunjukkan apakah pelanggan menggunakan layanan pencadangan data secara online."
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"],
            help="Menunjukkan apakah pelanggan berlangganan layanan perlindungan perangkat."
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"],
            help="Menunjukkan apakah pelanggan berlangganan layanan bantuan teknis."
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"],
            help="Menunjukkan apakah pelanggan menggunakan layanan streaming televisi."
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"],
            help="Menunjukkan apakah pelanggan menggunakan layanan streaming film."
        )

    with kolom3:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
            help="Durasi kontrak berlangganan: bulanan, satu tahun, atau dua tahun."
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"],
            help="Menunjukkan apakah pelanggan menggunakan tagihan elektronik tanpa dokumen kertas."
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ],
            help="Metode pembayaran tagihan yang digunakan pelanggan."
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            help="Total biaya layanan yang harus dibayar pelanggan setiap bulan."
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            help="Akumulasi seluruh biaya layanan yang telah dibayarkan pelanggan selama berlangganan."
        )

    tombol_prediksi = st.form_submit_button(
        "Predict Churn",
        use_container_width=True
    )

# Proses prediksi
if tombol_prediksi:

    data_pelanggan = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    probabilitas = model.predict_proba(data_pelanggan)[0][1]

    prediksi = int(probabilitas >= threshold)

    st.divider()
    st.subheader("Prediction Result")

    kolom_hasil1, kolom_hasil2 = st.columns(2)

    with kolom_hasil1:
        st.metric(
            "Churn Probability",
            f"{probabilitas * 100:.2f}%"
        )

    with kolom_hasil2:
        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.2f}%"
        )

    st.progress(float(probabilitas))

    if prediksi == 1:
        st.error("Pelanggan diprediksi berpotensi CHURN.")
        st.write(
            "Rekomendasi: prioritaskan pelanggan untuk "
            "program retensi dan evaluasi layanan."
        )
    else:
        st.success("Pelanggan diprediksi TIDAK CHURN.")
        st.write(
            "Pelanggan memiliki probabilitas churn di bawah "
            "threshold model."
        )
