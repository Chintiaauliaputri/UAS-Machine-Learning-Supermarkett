import streamlit as st
import pandas as pd
import joblib
import os
# =====================================
# 1. KONFIGURASI HALAMAN
# =====================================
st.set_page_config(
    page_title="Prediksi Rating Supermarket",
    page_icon="🛒",
    layout="wide"
)
# =====================================
# 2. MEMUAT MODEL MACHINE LEARNING
# =====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "model_prediksi_rating.pkl"
)
st.title("🛒 Prediksi Rating Pelanggan Supermarket")
st.write(
    "Aplikasi Machine Learning untuk memprediksi "
    "rating pelanggan supermarket menggunakan "
    "algoritma Random Forest Regressor."
)
st.divider()
# Memeriksa apakah file model tersedia
if not os.path.isfile(MODEL_PATH):
    st.error("File model tidak ditemukan!")
    st.write("Lokasi aplikasi:", BASE_DIR)
    st.write("File yang tersedia dalam repository:")
    try:
        st.write(os.listdir(BASE_DIR))
    except Exception as e:
        st.write(str(e))
    st.warning(
        "Pastikan file model_prediksi_rating.pkl "
        "sudah di-upload ke repository GitHub "
        "yang sama dengan app.py."
    )
    st.stop()
# Memuat model
try:
    model = joblib.load(MODEL_PATH)
    st.success("Model Machine Learning berhasil dimuat!")
except Exception as e:
    st.error("Gagal membaca file model.")
    st.code(str(e))
    st.stop()
# =====================================
# 3. FORM INPUT DATA
# =====================================
st.header("📝 Masukkan Data Transaksi")
col1, col2 = st.columns(2)
with col1:
    branch = st.selectbox(
        "Branch",
        ["A", "B", "C"]
    )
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
with col2:
    unit_price = st.number_input(
        "Unit Price",
        min_value=0.0,
        value=50.0,
        step=1.0
    )
    quantity = st.number_input(
        "Quantity",
        min_value=1,
        value=2,
        step=1
    )
    payment = st.selectbox(
        "Payment",
        ["Cash", "Credit card", "Ewallet"]
    )
    day = st.slider(
        "Day",
        min_value=1,
        max_value=31,
        value=15
    )
    month = st.selectbox(
        "Month",
        list(range(1, 13)),
        index=5
    )
    purchase_hour = st.slider(
        "Purchase Hour",
        min_value=0,
        max_value=23,
        value=12
    )
# =====================================
# 4. PROSES PREDIKSI
# =====================================
st.divider()
if st.button(
    "🔍 PREDIKSI RATING",
    use_container_width=True
):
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
    try:
        prediction = model.predict(input_data)[0]
        st.success("Prediksi berhasil dilakukan!")
        st.subheader("⭐ Hasil Prediksi Rating")
        st.metric(
            label="Prediksi Rating Pelanggan",
            value=f"{prediction:.2f} / 10"
        )
        if prediction >= 8:
            st.success(
                "Kategori: Sangat Puas 😊"
            )
        elif prediction >= 6:
            st.info(
                "Kategori: Puas 🙂"
            )
        elif prediction >= 4:
            st.warning(
                "Kategori: Cukup 😐"
            )
        else:
            st.error(
                "Kategori: Kurang Puas 😞"
            )
        with st.expander("Lihat Detail Data Input"):
            st.dataframe(
                input_data,
                use_container_width=True
            )
    except Exception as e:
        st.error("Terjadi kesalahan saat melakukan prediksi.")
        st.code(str(e))
# =====================================
# 5. INFORMASI APLIKASI
# =====================================
st.divider()
st.subheader("📊 Informasi Model")
st.write("""
- Algoritma: Random Forest Regressor
- Jenis Pembelajaran: Supervised Learning
- Tipe Prediksi: Regression
- Target Prediksi: Rating pelanggan
- Dataset: Supermarket Sales
""")
st.caption(
    "UAS Machine Learning | Prediksi Rating Pelanggan Supermarket"
)
