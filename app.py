import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🏠 House Price Prediction")
st.write("Enter the property details to get an estimated price.")

area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=5000, step=100)
bedrooms = st.slider("Bedrooms", 1, 6, 3)
bathrooms = st.slider("Bathrooms", 1, 5, 2)
stories = st.slider("Stories", 1, 4, 2)
parking = st.slider("Parking spaces", 0, 4, 1)
mainroad = st.selectbox("Main road access", ["yes", "no"])
airconditioning = st.selectbox("Air conditioning", ["yes", "no"])

if st.button("Predict Price"):
    data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad": 1 if mainroad == "yes" else 0,
        "airconditioning": 1 if airconditioning == "yes" else 0,
    }])
    price = model.predict(data)[0]
    st.success(f"Estimated price: ₹{price:,.0f}")
