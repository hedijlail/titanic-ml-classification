# 🚢 Titanic Survival Prediction — Machine Learning

A complete Machine Learning classification project that predicts whether a passenger survived the Titanic disaster.

The project covers the complete ML workflow, from data preprocessing and model training to evaluation, model saving, and deployment with Streamlit.

## 📌 Project Overview

The goal is to build a classification model that predicts:

* `0` → Did not survive
* `1` → Survived

Several Machine Learning models were tested and compared.

## 📊 Dataset

The project uses the Titanic dataset.

### Features

The model uses the following features:

* `pclass` — Passenger class
* `sex` — Passenger sex
* `age` — Passenger age
* `sibsp` — Number of siblings/spouses aboard
* `parch` — Number of parents/children aboard
* `fare` — Passenger fare
* `embarked` — Port of embarkation

### Target

* `survived`

## 🔧 Data Preprocessing

The project handles missing values using:

* Median imputation for numerical features
* Most-frequent imputation for categorical features

Categorical features are transformed using One-Hot Encoding.

For Logistic Regression, numerical features are additionally standardized using `StandardScaler`.

## 🤖 Models

Three classification models were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest

## 📈 Model Comparison

| Model               |   Accuracy |  Precision |     Recall |         F1 |    ROC-AUC |
| ------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression |     80.45% |     79.31% |     66.67% |     72.44% | **84.37%** |
| Decision Tree       | **82.68%** |     80.65% | **72.46%** | **76.34%** |     80.32% |
| Random Forest       |     81.56% | **81.03%** |     68.12% |     74.02% |     83.36% |

### 🏆 Best Model

Based on F1-score, the Decision Tree achieved the best performance in this experiment:

* Accuracy: **82.68%**
* Precision: **80.65%**
* Recall: **72.46%**
* F1-score: **76.34%**
* ROC-AUC: **80.32%**

Logistic Regression achieved the highest ROC-AUC at **84.37%**.

## 📉 Overfitting Analysis

The project also compares training and testing performance to detect overfitting.

Different Decision Tree depths were tested to study the relationship between model complexity and generalization.

## 📊 Feature Importance

The Random Forest model was also used to analyze feature importance.

The most influential features in the experiment included:

* Fare
* Age
* Sex
* Passenger class
* Number of siblings/spouses
* Number of parents/children
* Embarkation port

## 📈 ROC Curve

The Random Forest achieved:

**ROC-AUC = 0.834**

The ROC curve was used to evaluate the model's ability to distinguish between survivors and non-survivors across different classification thresholds.

## 🌐 Streamlit Application

The trained Decision Tree model was deployed using Streamlit.

The application allows the user to enter passenger information and receive:

* Survival prediction
* Survival probability

### Run the application

Install the required packages:

```bash
pip install -r requirements.txt
```

Then run:

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

🚀 Try the application online:

👉 Titanic Survival Predictor
https://titanic-ml-classification-ugfd8avhlazep2a6wrozmp.streamlit.app/

The application is deployed using Streamlit Community Cloud.

## 💾 Model Saving

The trained model and preprocessing pipeline are saved using `joblib`.

```text
titanic_model.pkl
titanic_preprocessor.pkl
```

This allows the application to make predictions without retraining the model.

## 🛠️ Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Streamlit
* Git / GitHub

## 📁 Project Structure

```text
titanic-ml-classification/
│
├── app.py
├── predict.py
├── test.py
├── titanic.csv
├── titanic_model.pkl
├── titanic_preprocessor.pkl
└── README.md
```

## 🎯 Learning Objectives

This project was created to practice:

* Data preprocessing
* Missing-value handling
* Feature encoding
* Feature scaling
* Train/test splitting
* Classification
* Model comparison
* Hyperparameter tuning
* Overfitting detection
* Confusion matrices
* Precision / Recall / F1
* ROC-AUC
* Feature importance
* Model persistence
* Machine Learning deployment
* Git and GitHub

## 🚀 Future Improvements

Possible improvements include:

* Cross-validation
* Better hyperparameter optimization
* Additional classification models
* Feature engineering
* Improved Streamlit UI
* Cloud deployment
* Testing on unseen datasets
