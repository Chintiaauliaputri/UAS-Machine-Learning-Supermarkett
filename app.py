
import streamlit as st
import pandas as pd
import joblib

# Memuat model
model = joblib.load("model_prediksi_rating.pkl")

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Rating Supermarket",
    page_icon="🛒",
    layout="centered"
)

# Judul aplikasi
st.title("🛒 Prediksi Rating Pelanggan Supermarket")

st.write(
    "Aplikasi Machine Learning untuk memprediksi "
    "rating pelanggan berdasarkan data transaksi supermarket."
)

st.divider()

# Input data pengguna
st.subheader("Masukkan Data Transaksi")

branch = st.selectbox("Branch", ["A", "B", "C"])

city = st.selectbox(
    "City",
    ["Yangon", "Mandalay", "Naypyitaw"]
)

customer_type = st.selectbox(
    "Customer Type",
    ["Member", "Normal"]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

product_line = st.selectbox(
    "Product Line",
    [
        "Electronic accessories",
        "Fashion accessories",
        "Food and beverages",
        "Health and beauty",
        "Home and lifestyle",
        "Sports and travel"
    ]
)

unit_price = st.number_input(
    "Unit Price",
    min_value=0.0,
    value=50.0
)

quantity = st.number_input(
    "Quantity",
    min_value=1,
    value=2
)

payment = st.selectbox(
    "Payment",
    ["Cash", "Credit card", "Ewallet"]
)

day = st.slider("Day", 1, 31, 15)

month = st.slider("Month", 1, 12, 6)

purchase_hour = st.slider(
    "Purchase Hour",
    0, 23, 12
)

# Tombol prediksi
if st.button("Prediksi Rating"):

    input_data = pd.DataFrame([{
        "Branch": branch,
        "City": city,
        "Customer type": customer_type,
        "Gender": gender,
        "Product line": product_line,
        "Unit price": unit_price,
        "Quantity": quantity,
        "Payment": payment,
        "Day": day,
        "Month": month,
        "Purchase Hour": purchase_hour
    }])

    prediction = model.predict(input_data)[0]

    prediction = max(0, min(10, prediction))

    st.success(
        f"Prediksi Rating Pelanggan: {prediction:.2f}"
    )

    st.info(
        "Prediksi ini dihasilkan menggunakan model "
        "Random Forest Regressor."
    )

st.divider()

st.caption("UAS Machine Learning - Analisis Penjualan Supermarket")
