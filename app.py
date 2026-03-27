import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import pickle
import qrcode
from io import BytesIO
import base64
import plotly.express as px
import os

# ==============================
# Load Models Safely
# ==============================
BASE_DIR = os.path.dirname(__file__)

def load_pickle(file):
    with open(os.path.join(BASE_DIR, "models", file), "rb") as f:
        return pickle.load(f)

model = load_pickle("food_insecurity_model.pkl")
health_encoder = load_pickle("health_encoder.pkl")
past_aid_encoder = load_pickle("past_aid_encoder.pkl")
scaler = load_pickle("scaler.pkl")

# ==============================
# Location Mapping
# ==============================
indian_states = {
    "Chennai": (13.0827, 80.2707),
    "Madurai": (9.9252, 78.1198),
    "Coimbatore": (11.0168, 76.9558),
    "Trichy": (10.7905, 78.7047),
    "Salem": (11.6643, 78.1460),
}

# ==============================
# Database Setup
# ==============================
def create_db():
    conn = sqlite3.connect("risk_data.db")
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS risk_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        aadhaar TEXT,
        age INTEGER,
        declared_income REAL,
        family_size INTEGER,
        electricity_usage REAL,
        job_status TEXT,
        ration_card_type TEXT,
        health_status INTEGER,
        past_aid INTEGER,
        risk_prediction REAL,
        risk_label TEXT,
        trust_score TEXT,
        place TEXT,
        latitude REAL,
        longitude REAL
    )''')
    conn.commit()
    conn.close()

create_db()

# ==============================
# DB Operations
# ==============================
def insert_record(values):
    conn = sqlite3.connect("risk_data.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO risk_records (
            name, aadhaar, age, declared_income, family_size, electricity_usage,
            job_status, ration_card_type, health_status, past_aid,
            risk_prediction, risk_label, trust_score, place, latitude, longitude
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, values)
    conn.commit()
    conn.close()

def get_data():
    conn = sqlite3.connect("risk_data.db")
    df = pd.read_sql("SELECT * FROM risk_records", conn)
    conn.close()
    return df

def delete_all_records():
    conn = sqlite3.connect("risk_data.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM risk_records")
    conn.commit()
    conn.close()

# ==============================
# Trust Score Logic
# ==============================
def estimate_trust(income, electricity, job, ration):
    if income < 10000 and electricity < 100 and job in ["Unemployed", "Daily Wage"] and ration == "BPL":
        return "High"
    elif income < 15000 or job in ["Daily Wage", "Salaried"]:
        return "Medium"
    return "Low"

# ==============================
# Risk Label
# ==============================
def get_risk_label(pred):
    if pred < 0.3:
        return "Low Risk 🟢"
    elif pred < 0.7:
        return "Medium Risk 🟡"
    else:
        return "High Risk 🔴"

# ==============================
# QR Generator
# ==============================
def generate_qr(name, aadhaar, trust, risk):
    data = f"Name: {name}\nAadhaar: {aadhaar}\nTrust: {trust}\nRisk: {risk:.2f}"
    qr = qrcode.make(data)
    buf = BytesIO()
    qr.save(buf)
    byte_im = buf.getvalue()
    encoded = base64.b64encode(byte_im).decode()
    return f'<img src="data:image/png;base64,{encoded}" width="200"/>'

# ==============================
# UI
# ==============================
st.title("📦 Food Insecurity Risk & Trust Estimation")

# Inputs
name = st.text_input("👤 Name")
aadhaar = st.text_input("🆔 Aadhaar Number")
age = st.number_input("🎂 Age", 1, 100, 25)
declared_income = st.number_input("💰 Income (₹)", 1000, 100000, 20000)
family_size = st.number_input("👨‍👩‍👧‍👦 Family Size", 1, 10, 4)
electricity_usage = st.number_input("⚡ Electricity Usage", 0, 500, 90)

job_status = st.selectbox("💼 Job Status", ["Unemployed", "Daily Wage", "Salaried", "Self-Employed"])
ration_card_type = st.selectbox("🪪 Ration Card", ["APL", "BPL", "Antyodaya"])
health_status = st.selectbox("❤️ Health", ["Poor", "Average", "Good", "Very Good", "Excellent"])
past_aid = st.selectbox("🎁 Past Aid", ["No", "Yes"])
place = st.selectbox("📍 Location", list(indian_states.keys()))

latitude, longitude = indian_states[place]

# ==============================
# Prediction
# ==============================
if st.button("🚀 Predict & Store"):
    try:
        # Mask Aadhaar
        masked_aadhaar = "XXXX-XXXX-" + aadhaar[-4:]

        # Encode
        job_encoded = ["Unemployed", "Daily Wage", "Salaried", "Self-Employed"].index(job_status)
        health_encoded = health_encoder.transform([health_status])[0]
        past_aid_encoded = past_aid_encoder.transform([past_aid])[0]

        # Features
        features = [age, declared_income, family_size, electricity_usage, job_encoded]
        scaled = scaler.transform([features])

        prediction = float(model.predict(scaled)[0])
        risk_label = get_risk_label(prediction)
        trust = estimate_trust(declared_income, electricity_usage, job_status, ration_card_type)

        # Store
        insert_record((
            name, masked_aadhaar, age, declared_income, family_size, electricity_usage,
            job_status, ration_card_type, health_encoded, past_aid_encoded,
            prediction, risk_label, trust, place, latitude, longitude
        ))

        # Output
        st.success(f"✅ {risk_label} ({prediction:.2f}) | Trust: {trust}")
        st.markdown(generate_qr(name, masked_aadhaar, trust, prediction), unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ Error: {e}")

# ==============================
# Display Data
# ==============================
st.subheader("📊 Stored Data")
df = get_data()
st.dataframe(df)

if st.button("🗑️ Clear All Records"):
    delete_all_records()
    st.warning("All records deleted!")

# ==============================
# Map Visualization
# ==============================
if not df.empty:
    st.subheader("🗺️ Risk Map")

    fig = px.scatter_mapbox(
        df,
        lat="latitude",
        lon="longitude",
        text="place",
        color="risk_prediction",
        size="risk_prediction",
        color_continuous_scale="Reds",
        zoom=5,
        mapbox_style="carto-positron"
    )

    st.plotly_chart(fig)