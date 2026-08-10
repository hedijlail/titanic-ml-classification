import pandas as pd
import joblib


# Load model
model = joblib.load(
    "titanic_model.pkl"
)

# Load preprocessor
preprocessor = joblib.load(
    "titanic_preprocessor.pkl"
)


# New passenger
passenger = pd.DataFrame({

    "pclass": [3],

    "sex": ["male"],

    "age": [5],

    "sibsp": [0],

    "parch": [0],

    "fare": [10],

    "embarked": ["S"]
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


print("Prediction:", prediction[0])

print(
    "Survival probability:",
    probability[0][1]
)