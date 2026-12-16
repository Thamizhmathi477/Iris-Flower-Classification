
import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("iris_model.pkl")

st.title("🌸 Iris Flower Prediction")
st.write("Predict the species of an Iris flower using Machine Learning.")

st.sidebar.header("Flower Measurements")

sepal_length = st.sidebar.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.sidebar.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.sidebar.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.sidebar.slider("Petal Width", 0.1, 2.5, 0.2)

if st.button("Predict Flower"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)

    flower_names = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    st.success("Predicted Flower: " + flower_names[prediction[0]])
