import streamlit as st
import pandas as pd
import pickle

# Load model
@st.cache_resource
def load_model():
    with open("churn_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Prediction App")
st.write("Upload a CSV file of customer data to predict churn using a trained AIML model.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("Preview of Uploaded Data")
    st.dataframe(data.head())

    try:
        predictions = model.predict(data)
        probabilities = model.predict_proba(data)[:, 1]

        results = data.copy()
        results["Churn_Prediction"] = predictions
        results["Churn_Probability"] = probabilities

        st.subheader("Prediction Results")
        st.dataframe(results.head())

        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )
    except Exception as e:
        st.error(f"⚠️ Error while predicting: {e}")
else:
    st.info("👆 Please upload a CSV file to start predictions.")

st.markdown("---")
st.caption("Made with ❤️ using Streamlit | Pranjal Pachauri - AIML Project")