import streamlit as st
import pandas as pd
import joblib


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)


# =====================================================
# LOAD MODEL + PREPROCESSOR
# =====================================================

model = joblib.load(
    "titanic_model.pkl"
)

preprocessor = joblib.load(
    "titanic_preprocessor.pkl"
)


# =====================================================
# TITLE
# =====================================================

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger information to predict survival."
)


# =====================================================
# INPUTS
# =====================================================

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

age = st.number_input(
    "Age",
    min_value=0.0,
    max_value=100.0,
    value=25.0
)

sibsp = st.number_input(
    "Siblings / Spouses",
    min_value=0,
    max_value=10,
    value=0
)

parch = st.number_input(
    "Parents / Children",
    min_value=0,
    max_value=10,
    value=0
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    value=10.0
)

embarked = st.selectbox(
    "Port of Embarkation",
    ["S", "C", "Q"]
)


# =====================================================
# PREDICTION BUTTON
# =====================================================

if st.button("Predict Survival"):

    # Create DataFrame
    passenger = pd.DataFrame({

        "pclass": [pclass],

        "sex": [sex],

        "age": [age],

        "sibsp": [sibsp],

        "parch": [parch],

        "fare": [fare],

        "embarked": [embarked]
    })


    # Preprocess
    passenger_processed = (
        preprocessor.transform(
            passenger
        )
    )


    # Prediction
    prediction = model.predict(
        passenger_processed
    )


    # Probability
    probability = model.predict_proba(
        passenger_processed
    )


    survival_probability = (
        probability[0][1]
    )


    # =================================================
    # RESULT
    # =================================================

    st.subheader("Prediction")

    if prediction[0] == 1:

        st.success(
            "🟢 Passenger predicted to survive."
        )

    else:

        st.error(
            "🔴 Passenger predicted not to survive."
        )


    # Probability

    st.write(
        f"Survival probability: "
        f"{survival_probability:.2%}"
    )


    # Progress bar

    st.progress(
        float(survival_probability)
    )