import streamlit as st
import pandas as pd
import pickle
from Train_Model import train

st.set_page_config(page_title="Car Price Prediction", page_icon="🚘", layout="wide")
st.title("🚘Car Price Prediction 🚘")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Data Preview:")
    st.dataframe(df.head())
    st.success("File uploaded successfully!💯")

    scores,best_model_name = train(df)

    st.markdown("### Model Performance:📈")
    for model_name, score in scores.items():
        st.write(f"{model_name}: R^2 Score = {score:.2f}")
    st.success(f"Best Model: {best_model_name} with R^2 Score: {scores[best_model_name]:.2f}💯")

    brand = st.selectbox("Select Car Brand", df["brand"].unique())
    year = st.number_input("Enter Year of Manufacture", min_value=1990, max_value=2024, value=2015)
    km_driven = st.number_input("Enter Kilometers Driven", min_value=0, value=50000)
    fuel_type = st.selectbox("Select Fuel Type", df["fuel_type"].unique())  

    if st.button("Predict Price"):
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)

        brand_code = df["brand"].astype('category').cat.codes[df["brand"] == brand].iloc[0]
        fuel_type_code = df["fuel_type"].astype('category').cat.codes[df["fuel_type"] == fuel_type].iloc[0]

        input_data = [[brand_code, year, km_driven, fuel_type_code]]
        predicted_price = model.predict(input_data)[0]
        st.success(f"Predicted Price: ₹{predicted_price:.2f}💰")

