import streamlit as st
import pandas as pd
import pickle
import re

try:
    with open('model_svm_linear.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    
    with open('tfidf_vectorizer.pkl', 'rb') as vocab_file:
        vectorizer = pickle.load(vocab_file)
except FileNotFoundError:
    st.error("File model tidak ditemukan! Pastikan file .pkl sudah diupload.")
    st.stop()

kamus_gaul = {
    'yg': 'yang', 'ga': 'tidak', 'gak': 'tidak', 'nggak': 'tidak', 
    'kaga': 'tidak', 'tdk': 'tidak', 'jgn': 'jangan', 'jan': 'jangan',
    'sy': 'saya', 'aku': 'saya', 'gw': 'saya', 'gue': 'saya',
    'sdh': 'sudah', 'udh': 'sudah', 'dah': 'sudah', 'blm': 'belum',
    'bgt': 'banget', 'bet': 'banget', 'beud': 'banget',
    'tp': 'tapi', 'tpi': 'tapi', 'krn': 'karena', 'karna': 'karena',
    'jd': 'jadi', 'jdi': 'jadi', 'bs': 'bisa', 'utk': 'untuk',
    'dlm': 'dalam', 'dr': 'dari', 'kl': 'kalau', 'klo': 'kalau', 
    'kalo': 'kalau', 'aja': 'saja', 'mbg': 'program makan bergizi gratis'
}

def cleaning_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    new_words = [kamus_gaul[word] if word in kamus_gaul else word for word in words]
    return " ".join(new_words)

st.set_page_config(page_title="Analisis Sentimen Makan Bergizi Gratis di Media Sosial Tiktok Menggunakan Support Vector Machine",layout="centered")

st.title("Analisis Sentimen Program Makan Bergizi Gratis")
st.write("Aplikasi ini menggunakan **Support Vector Machine (SVM)** untuk mendeteksi sentimen komentar Tiktok.")

# Input User
input_text = st.text_area("Masukkan Komentar di sini:", height=150)

if st.button("Prediksi Sentimen"):
    if input_text:
        # 1. Bersihkan Teks
        text_clean = cleaning_text(input_text)
        
        # 2. Ubah ke Angka (Vektorisasi)
        text_vec = vectorizer.transform([text_clean])
        
        # 3. Prediksi
        hasil_prediksi = model.predict(text_vec)[0] # Hasilnya 0 atau 1 (atau label string)
        
        # 4. Tampilkan Hasil
        st.subheader("Hasil Analisis:")
        
        # Sesuaikan logika ini dengan label kamu (apakah 0/1 atau 'Positif'/'Negatif')
        # Cek output model kamu di Colab dulu. Asumsi di sini: 1=Positif, 0=Negatif
        
        if str(hasil_prediksi) == '1' or str(hasil_prediksi).lower() == 'positif':
            st.success(f"😊 Sentimen: **POSITIF**")
        else:
            st.error(f"😡 Sentimen: **NEGATIF**")
            
        with st.expander("Lihat Teks Bersih"):
            st.write(text_clean)
            
    else:
        st.warning("Silakan masukkan teks komentar terlebih dahulu.")