
import streamlit as st
import pandas as pd
import joblib
import json

# Load saved model
model = joblib.load("models/airline_model.pkl")

with open("defaults.json", "r") as file:
    defaults = json.load(file)

st.set_page_config(
    page_title="Airline Satisfaction Engine",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Airline Satisfaction Engine")

st.write(
    "Predict passenger satisfaction using Machine Learning."
)

st.subheader("Enter Passenger Details")

# Five user inputs
gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.number_input(
    "Passenger Age",
    min_value=1,
    max_value=100,
    value=25
)

travel = st.selectbox(
    "Type of Travel",
    ["Business travel", "Personal Travel"]
)

travel_class = st.selectbox(
    "Travel Class",
    ["Business", "Eco", "Eco Plus"]
)

distance = st.number_input(
    "Flight Distance",
    min_value=1,
    max_value=10000,
    value=1000
)

if st.button("Predict Satisfaction"):

    # Fill remaining features with training-set defaults
    passenger = defaults.copy()

    passenger["Gender"] = gender
    passenger["Age"] = age
    passenger["Type of Travel"] = travel
    passenger["Class"] = travel_class
    passenger["Flight Distance"] = distance

    input_data = pd.DataFrame([passenger])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Passenger is likely to be SATISFIED!")
    else:
        st.warning(
            "Passenger is likely to be NEUTRAL OR DISSATISFIED."
        )

    st.write(
        f"Satisfaction probability: {probability[1] * 100:.2f}%"
    )

    st.write(
        f"Neutral or dissatisfied probability: "
        f"{probability[0] * 100:.2f}%"
    )

st.divider()

st.caption(
    "Powered by Naive Bayes, Decision Tree, "
    "K-Means, PCA and Optimized XGBoost."
)
