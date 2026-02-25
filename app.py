# ==============================
# AI Shield – Multi Fraud Detection System
# Hackathon Prototype
# ==============================

import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import re

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="AI Shield",
    page_icon="🛡️",
    layout="wide"
)

# ------------------------------
# Custom CSS Styling
# ------------------------------
st.markdown("""
<style>
.main {
    background-color: #F8FAFC;
}
.stButton>button {
    background-color: #14B8A6;
    color: white;
    border-radius: 8px;
    height: 3em;
    width: 100%;
}
.result-card {
    padding: 20px;
    border-radius: 10px;
    font-size: 20px;
    text-align: center;
}
.safe {
    background-color: #DCFCE7;
    color: #166534;
}
.fraud {
    background-color: #FECACA;
    color: #991B1B;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------
# Database Setup
# ------------------------------
conn = sqlite3.connect("database.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    module TEXT,
    input_data TEXT,
    result TEXT,
    probability REAL
)
""")
conn.commit()

# ------------------------------
# Sidebar Navigation
# ------------------------------
st.sidebar.title("🛡️ AI Shield")
menu = st.sidebar.radio(
    "Navigation",
    ["Home",
     "Credit Card Fraud Detection",
     "Phishing URL Detection",
     "SMS / OTP Scam Detection",
     "About Project"]
)

# ------------------------------
# Mock Credit Card Model
# ------------------------------
cc_model = LogisticRegression()
X_mock = np.random.rand(100, 3)
y_mock = np.random.randint(0, 2, 100)
cc_model.fit(X_mock, y_mock)

# ------------------------------
# Mock Phishing Model
# ------------------------------
phish_model = LogisticRegression()
X_mock2 = np.random.rand(100, 3)
y_mock2 = np.random.randint(0, 2, 100)
phish_model.fit(X_mock2, y_mock2)

# ------------------------------
# SMS Spam Model
# ------------------------------
sms_data = ["win money now", "your otp is 1234",
            "hello how are you", "free prize click link"]
sms_labels = [1, 0, 0, 1]

vectorizer = CountVectorizer()
X_sms = vectorizer.fit_transform(sms_data)
sms_model = MultinomialNB()
sms_model.fit(X_sms, sms_labels)

# ======================================================
# HOME PAGE
# ======================================================
if menu == "Home":
    st.title("🛡️ AI Shield – Multi Fraud Detection System")
    st.markdown("### AI Powered Protection Against Digital Fraud")

    col1, col2, col3 = st.columns(3)

    col1.info("💳 Credit Card Fraud Detection")
    col2.info("🌐 Phishing URL Detection")
    col3.info("📩 SMS / OTP Scam Detection")

    st.markdown("---")
    st.subheader("📊 Prediction History")

    df = pd.read_sql_query("SELECT * FROM history", conn)
    st.dataframe(df, use_container_width=True)

# ======================================================
# CREDIT CARD FRAUD PAGE
# ======================================================
elif menu == "Credit Card Fraud Detection":
    st.header("💳 Credit Card Transaction Fraud Detection")

    amount = st.number_input("Transaction Amount")
    time = st.number_input("Transaction Time (in seconds)")
    location = st.number_input("Location Code")

    if st.button("Check Transaction"):
        features = np.array([[amount, time, location]])
        prediction = cc_model.predict(features)[0]
        probability = cc_model.predict_proba(features)[0][1]

        if prediction == 0:
            result = "Safe Transaction"
            st.markdown(
                f'<div class="result-card safe">✅ {result}<br>Fraud Probability: {probability:.2f}</div>',
                unsafe_allow_html=True
            )
        else:
            result = "Fraud Detected"
            st.markdown(
                f'<div class="result-card fraud">❌ {result}<br>Fraud Probability: {probability:.2f}</div>',
                unsafe_allow_html=True
            )

        cursor.execute(
            "INSERT INTO history (module, input_data, result, probability) VALUES (?, ?, ?, ?)",
            ("Credit Card", str(features), result, float(probability))
        )
        conn.commit()

# ======================================================
# PHISHING URL PAGE
# ======================================================
elif menu == "Phishing URL Detection":
    st.header("🌐 Phishing URL Detection")

    url = st.text_input("Enter URL")

    if st.button("Check URL"):
        length = len(url)
        https = 1 if "https" in url else 0
        special = len(re.findall(r"[?=&]", url))

        features = np.array([[length, https, special]])
        prediction = phish_model.predict(features)[0]
        probability = phish_model.predict_proba(features)[0][1]

        if prediction == 0:
            result = "Safe URL"
            st.markdown(
                f'<div class="result-card safe">✅ {result}<br>Risk Score: {probability:.2f}</div>',
                unsafe_allow_html=True
            )
        else:
            result = "Phishing URL"
            st.markdown(
                f'<div class="result-card fraud">❌ {result}<br>Risk Score: {probability:.2f}</div>',
                unsafe_allow_html=True
            )

        cursor.execute(
            "INSERT INTO history (module, input_data, result, probability) VALUES (?, ?, ?, ?)",
            ("Phishing URL", url, result, float(probability))
        )
        conn.commit()

# ======================================================
# SMS SCAM PAGE
# ======================================================
elif menu == "SMS / OTP Scam Detection":
    st.header("📩 SMS / OTP Scam Detection")

    message = st.text_area("Enter SMS Message")

    if st.button("Analyze Message"):
        transformed = vectorizer.transform([message])
        prediction = sms_model.predict(transformed)[0]
        probability = sms_model.predict_proba(transformed)[0][1]

        if prediction == 0:
            result = "Safe Message"
            st.markdown(
                f'<div class="result-card safe">✅ {result}<br>Spam Probability: {probability:.2f}</div>',
                unsafe_allow_html=True
            )
        else:
            result = "Spam / Fraud Message"
            st.markdown(
                f'<div class="result-card fraud">❌ {result}<br>Spam Probability: {probability:.2f}</div>',
                unsafe_allow_html=True
            )

        cursor.execute(
            "INSERT INTO history (module, input_data, result, probability) VALUES (?, ?, ?, ?)",
            ("SMS Scam", message, result, float(probability))
        )
        conn.commit()

# ======================================================
# ABOUT PAGE
# ======================================================
elif menu == "About Project":
    st.title("📘 About AI Shield")
    st.write("""
    AI Shield is a Multi-Fraud Detection System designed for hackathon prototype.

    Features:
    - Real-time Credit Card Fraud Detection
    - Phishing URL Classification
    - SMS Scam Detection using NLP
    - SQLite Database for history tracking
    - Clean and modern UI design
    """)