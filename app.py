import streamlit as st
import pandas as pd
import pickle
import numpy as np
import re
import os

# ==============================
# UTILITY FUNCTIONS
# ==============================
def extract_number(text):
    if text is None:
        return None
    text = str(text)
    match = re.findall(r'\d+\.?\d*', text)
    if not match:
        return None
    try:
        return float(match[0])
    except:
        return None


def load_artifacts():
    model_path = "model/model.pkl"
    encoder_path = "model/encoder.pkl"
    scaler_path = "model/scaler.pkl"

    missing = [p for p in (model_path, encoder_path, scaler_path) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"File model hilang: {missing}")

    model = pickle.load(open(model_path, "rb"))
    encoder = pickle.load(open(encoder_path, "rb"))
    scaler = pickle.load(open(scaler_path, "rb"))
    return model, encoder, scaler


try:
    model, encoder, scaler = load_artifacts()
except:
    st.error(" Model belum dilatih. Jalankan training terlebih dahulu.")
    st.stop()

encoder_gejala = list(encoder.classes_)


symptom_mapping = {
    "Nafsu Makan Berkurang": "Reduced Appetite",
    "Produksi Susu Menurun": "Decreased Milk Yield",
    "Luka Kulit": "Skin Lesions",
    "Bersin": "Sneezing",
    "Sendi Bengkak": "Swollen Joints",
    "Kaki Bengkak": "Swollen Legs",
    "Muntah": "Vomiting",
    "Penurunan Berat": "Weight Loss",
    "Demam": "Fever",
    "Lesu": "Lethargy",
    "Diare": "Diarrhea",
    "Kesulitan Bernapas": "Labored Breathing",
    "Hidung Berlendir": "Nasal Discharge",
    "Mata Berair": "Eye Discharge",
    "Batuk": "Coughing",
}

symptom_list_id = [
    indo for indo, eng in symptom_mapping.items()
    if eng in encoder_gejala
]

animal_mapping = {
    "Kucing": "Cat",
    "Sapi": "Cow",
    "Anjing": "Dog",
    "Kambing": "Goat",
    "Kuda": "Horse",
    "Babi": "Pig",
    "Kelinci": "Rabbit"
}

animal_list_id = list(animal_mapping.keys())


st.set_page_config(page_title="Diagnosa Penyakit Hewan", page_icon="", layout="wide")

st.markdown("""
<style>

body {
    background: linear-gradient(135deg, #FFDEE9, #B5FFFC);
}

/* CARD GLASS STYLE */
.card {
    background: rgba(255,255,255,0.75);
    padding: 25px;
    border-radius: 18px;
    backdrop-filter: blur(6px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
    animation: fadeIn 0.8s ease;
}

/* HEADER TEXT */
.header-title {
    font-size: 42px;
    color: #FF5F5F;
    font-weight: 900;
    text-shadow: 2px 2px 8px rgba(255,90,90,0.25);
}

.subtext {
    font-size: 17px;
    color: #444;
    margin-bottom: 15px;
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(135deg, #FF6A88, #FFB86C);
    color: white;
    padding: 10px 20px;
    border-radius: 12px;
    border: none;
    font-size: 16px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(135deg, #FF9A8B, #FF6A88);
}

/* ANIMATION */
@keyframes fadeIn {
    from {opacity:0; transform:translateY(10px);}
    to {opacity:1; transform:translateY(0);}
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div style="text-align:center; margin-top:20px;">
    <h1 class="header-title"> Diagnosa Penyakit Hewan</h1>
    <p class="subtext">Masukkan data hewan & gejala untuk mendapatkan hasil diagnosa cepat.</p>
            
</div>
""", unsafe_allow_html=True)


with st.form("form_prediksi"):

    st.markdown("###  Informasi Hewan")

    col1, col2 = st.columns(2)
    with col1:
        animal_id = st.selectbox("Jenis Hewan", animal_list_id)
        age_text = st.text_input("Umur (cth: 3 tahun)")
    with col2:
        weight_text = st.text_input("Berat (cth: 25 kg)")
        duration_text = st.text_input("Lama Sakit (cth: 5 hari)")

    st.markdown("---")
    st.markdown("### Pilih Gejala")

    colA, colB, colC = st.columns(3)
    with colA:
        sym1_id = st.selectbox("Gejala 1", symptom_list_id)
    with colB:
        sym2_id = st.selectbox("Gejala 2", symptom_list_id)
    with colC:
        sym3_id = st.selectbox("Gejala 3", symptom_list_id)

    submit = st.form_submit_button(" Diagnosa Sekarang")

st.markdown('</div>', unsafe_allow_html=True)

if submit:

    age = extract_number(age_text)
    weight = extract_number(weight_text)
    duration = extract_number(duration_text)

    if None in (age, weight, duration):
        st.error(" Umur / Berat / Lama sakit harus berisi angka!")
        st.stop()

    animal = animal_mapping[animal_id]
    sym1 = symptom_mapping[sym1_id]
    sym2 = symptom_mapping[sym2_id]
    sym3 = symptom_mapping[sym3_id]

    def safe_encode(val):
        return encoder.transform([val])[0] if val in encoder.classes_ else -1

    enc1 = safe_encode(sym1)
    enc2 = safe_encode(sym2)
    enc3 = safe_encode(sym3)

    scaled = scaler.transform([[age, weight, duration]])[0]

    final = np.array([scaled[0], scaled[1], scaled[2], enc1, enc2, enc3]).reshape(1, -1)

    pred = model.predict(final)[0]

    st.success(f"🎯 **Hasil Diagnosa: {pred}**")
    st.info("⚠️ Ini hanya diagnosa awal. Untuk kepastian, periksakan hewan ke dokter hewan.")


st.markdown("### Tabel Terjemahan Penyakit")
disease_translation = {
    "Rabbit Viral Hemorrhagic Disease": "Penyakit Hemoragik Viral pada Kelinci",
    "Mastitis": "Radang Kelenjar Susu",
    "Foot and Mouth Disease": "Penyakit Kuku dan Mulut",
    "Respiratory Infection": "Infeksi Saluran Pernapasan",
    "Gastroenteritis": "Radang Lambung & Usus",
    "Skin Infection": "Infeksi Kulit",
    "Parvovirus": "Infeksi Parvovirus",
    "Rabies": "Penyakit Rabies",
    "Tuberculosis": "TBC pada Hewan",
    "Pneumonia": "Pneumonia",
    "Influenza Virus Infection": "Infeksi Virus Influenza",
    "Colic": "Kolik",
    "Lumpy Skin Disease": "LSD (Penyakit Kulit Berbenjol)",
    "Internal Parasite Infection": "Infeksi Parasit Dalam",
    "External Parasite Infection": "Infeksi Parasit Luar",
    "Leptospirosis": "Leptospirosis",
    "Tetanus": "Tetanus",
    "Enteritis": "Radang Usus",
    "Conjunctivitis": "Konjungtivitis",
    "Dermatitis": "Dermatitis",
    "Otitis": "Otitis",
    "Heartworm Disease": "Cacing Jantung",
    "Feline Panleukopenia": "Panleukopenia Kucing",
    "Canine Distemper": "Distemper Anjing",
    "Anthrax": "Antraks",
    "Brucellosis": "Bruselosis",
    "Salmonellosis": "Salmonelosis",
    "Pasteurellosis": "Pasturelosis",
    "Ringworm": "Kurap",
    "Metritis": "Radang Rahim",
}

df_translate = pd.DataFrame(list(disease_translation.items()),
                            columns=["Nama Penyakit (Inggris)", "Nama Penyakit (Indonesia)"])

st.table(df_translate)
