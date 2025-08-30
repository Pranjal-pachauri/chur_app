import streamlit as st
import pandas as pd
import numpy as np
import os
import urllib.request
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

MODEL_FILE = "churn_model.pkl"
DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATA_URL = "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ✅ Function to train model if missing
def train_and_save_model():
    if not os.path.exists(DATA_FILE):
        st.info("Dataset not found. Downloading...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        st.success("Dataset downloaded!")

    df = pd.read_csv(DATA_FILE)

    # Handle missing values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Encode categorical variables
    le = LabelEncoder()
    for column in df.select_dtypes(include=['object']).columns:
        df[column] = le.fit_transform(df[column])

    # Features & target
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Save model
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

    return model

# ✅ Load or train model
def load_model():
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            model = pickle.load(f)
    else:
        st.warning("Model not found. Training new model...")
        model = train_and_save_model()
        st.success("Model trained and saved!")
    return model

model = load_model()

# ✅ Streamlit UI
st.title("📊 Customer Churn Prediction App")

st.write("Enter customer details below to predict churn:")

tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0, max_value=500, value=50)
total_charges = st.number_input("Total Charges", min_value=0, max_value=10000, value=600)

# For simplicity, only using numeric fields here
input_data = pd.DataFrame([[tenure, monthly_charges, total_charges]],
                          columns=["tenure", "MonthlyCharges", "TotalCharges"])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.error("⚠️ This customer is likely to churn.")
    else:
        st.success("✅ This customer is likely to stay.")
