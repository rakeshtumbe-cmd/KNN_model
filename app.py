import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Customer Spending Predictor", page_icon="🛍️", layout="centered"
)

st.title("🛍️ Customer Spending Category Prediction")
st.write(
    "Predict whether a customer belongs to the **Low**, **Medium**, or **High** "
    "Spending Category using a K-Nearest Neighbors (KNN) model."
)


# Load the saved pipeline
@st.cache_resource
def load_model():
    return joblib.load("customer_knn_model.pkl")


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found! Please run `python train.py` first.")
    st.stop()

# User input section
st.subheader("Enter Customer Details")

annual_income = st.number_input(
    "Annual Income (in Lakhs ₹)",
    min_value=1.0,
    max_value=500.0,
    value=50.0,
    step=1.0,
)

spending_score = st.slider(
    "Spending Score (1 - 100)", min_value=1, max_value=100, value=50
)

# Prediction button
if st.button("Predict Spending Category", type="primary"):
    input_df = pd.DataFrame({
        "Annual_Income": [annual_income],
        "Spending_Score": [spending_score],
    })

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    classes = model.classes_

    st.success(f"### Predicted Category: **{prediction} Spending**")

    # Display confidence probabilities
    st.write("**Prediction Confidence:**")
    prob_df = pd.DataFrame(
        {"Category": classes, "Probability (%)": (probabilities * 100).round(2)}
    )
    st.dataframe(prob_df, hide_index=True, use_container_width=True)
