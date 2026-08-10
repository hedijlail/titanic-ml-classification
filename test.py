# ============================================================
# TITANIC CLASSIFICATION PROJECT
# Logistic Regression vs Decision Tree vs Random Forest
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)


# ============================================================
# 1. LOAD DATA
# ============================================================

df = sns.load_dataset("titanic")

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 2. REMOVE UNNECESSARY COLUMNS
# ============================================================

df = df.drop(
    columns=["deck", "embark_town"]
)


# ============================================================
# 3. FEATURES + TARGET
# ============================================================

features = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked"
]

X = df[features]

y = df["survived"]


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ============================================================
# 5. FEATURE TYPES
# ============================================================

numerical_features = [
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare"
]

categorical_features = [
    "sex",
    "embarked"
]


# ============================================================
# 6. PREPROCESSING FOR LOGISTIC REGRESSION
# ============================================================

numerical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "scaler",
        StandardScaler()
    )
])


categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),

    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])


preprocessor = ColumnTransformer([
    (
        "num",
        numerical_pipeline,
        numerical_features
    ),

    (
        "cat",
        categorical_pipeline,
        categorical_features
    )
])


# ============================================================
# 7. PREPROCESS DATA
# ============================================================

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)


# ============================================================
# 8. LOGISTIC REGRESSION
# ============================================================

logistic_model = LogisticRegression(
    random_state=42
)

logistic_model.fit(
    X_train_processed,
    y_train
)


# ============================================================
# 9. LOGISTIC PREDICTION
# ============================================================

y_pred_logistic = logistic_model.predict(
    X_test_processed
)


# ============================================================
# 10. LOGISTIC METRICS
# ============================================================

logistic_accuracy = accuracy_score(
    y_test,
    y_pred_logistic
)

logistic_precision = precision_score(
    y_test,
    y_pred_logistic
)

logistic_recall = recall_score(
    y_test,
    y_pred_logistic
)

logistic_f1 = f1_score(
    y_test,
    y_pred_logistic
)

logistic_auc = roc_auc_score(
    y_test,
    logistic_model.predict_proba(
        X_test_processed
    )[:, 1]
)


print("\n================================")
print("LOGISTIC REGRESSION")
print("================================")

print("Accuracy:", logistic_accuracy)
print("Precision:", logistic_precision)
print("Recall:", logistic_recall)
print("F1:", logistic_f1)
print("AUC:", logistic_auc)


# ============================================================
# 11. LOGISTIC CONFUSION MATRIX
# ============================================================

print("\nLogistic Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred_logistic
    )
)


# ============================================================
# 12. LOGISTIC THRESHOLD = 0.3
# ============================================================

logistic_probabilities = (
    logistic_model
    .predict_proba(X_test_processed)[:, 1]
)

y_pred_03 = (
    logistic_probabilities >= 0.3
).astype(int)


print("\n================================")
print("LOGISTIC THRESHOLD = 0.3")
print("================================")

print(
    "Precision:",
    precision_score(
        y_test,
        y_pred_03
    )
)

print(
    "Recall:",
    recall_score(
        y_test,
        y_pred_03
    )
)

print(
    "F1:",
    f1_score(
        y_test,
        y_pred_03
    )
)


# ============================================================
# 13. PREPROCESSING FOR TREE MODELS
# ============================================================

tree_numerical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])


tree_categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),

    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])


tree_preprocessor = ColumnTransformer([
    (
        "num",
        tree_numerical_pipeline,
        numerical_features
    ),

    (
        "cat",
        tree_categorical_pipeline,
        categorical_features
    )
])


X_train_tree = tree_preprocessor.fit_transform(
    X_train
)

X_test_tree = tree_preprocessor.transform(
    X_test
)


# ============================================================
# 14. DECISION TREE
# ============================================================

tree_model = DecisionTreeClassifier(
    random_state=42
)

tree_model.fit(
    X_train_tree,
    y_train
)


# ============================================================
# 15. DECISION TREE PREDICTION
# ============================================================

y_pred_tree = tree_model.predict(
    X_test_tree
)


# ============================================================
# 16. DECISION TREE METRICS
# ============================================================

tree_accuracy = accuracy_score(
    y_test,
    y_pred_tree
)

tree_precision = precision_score(
    y_test,
    y_pred_tree
)

tree_recall = recall_score(
    y_test,
    y_pred_tree
)

tree_f1 = f1_score(
    y_test,
    y_pred_tree
)

tree_auc = roc_auc_score(
    y_test,
    tree_model.predict_proba(
        X_test_tree
    )[:, 1]
)


print("\n================================")
print("DECISION TREE")
print("================================")

print("Accuracy:", tree_accuracy)
print("Precision:", tree_precision)
print("Recall:", tree_recall)
print("F1:", tree_f1)
print("AUC:", tree_auc)


# ============================================================
# 17. DECISION TREE CONFUSION MATRIX
# ============================================================

print("\nDecision Tree Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred_tree
    )
)


# ============================================================
# 18. CHECK TREE OVERFITTING
# ============================================================

tree_train_prediction = tree_model.predict(
    X_train_tree
)

tree_train_accuracy = accuracy_score(
    y_train,
    tree_train_prediction
)

print("\n================================")
print("DECISION TREE OVERFITTING")
print("================================")

print(
    "Train Accuracy:",
    tree_train_accuracy
)

print(
    "Test Accuracy:",
    tree_accuracy
)


# ============================================================
# 19. TEST DIFFERENT TREE DEPTHS
# ============================================================

depths = [
    2,
    3,
    4,
    5,
    6,
    8,
    10,
    None
]

print("\n================================")
print("TREE DEPTH EXPERIMENT")
print("================================")

for depth in depths:

    tree = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    tree.fit(
        X_train_tree,
        y_train
    )

    train_prediction = tree.predict(
        X_train_tree
    )

    test_prediction = tree.predict(
        X_test_tree
    )

    train_accuracy = accuracy_score(
        y_train,
        train_prediction
    )

    test_accuracy = accuracy_score(
        y_test,
        test_prediction
    )

    print(
        f"Depth: {depth} | "
        f"Train: {train_accuracy:.3f} | "
        f"Test: {test_accuracy:.3f}"
    )


# ============================================================
# 20. DECISION TREE GRID SEARCH
# ============================================================

tree_param_grid = {
    "max_depth": [
        2,
        3,
        4,
        5,
        6,
        8,
        10,
        None
    ]
}


tree_grid = GridSearchCV(
    estimator=DecisionTreeClassifier(
        random_state=42
    ),

    param_grid=tree_param_grid,

    cv=5,

    scoring="f1"
)


tree_grid.fit(
    X_train_tree,
    y_train
)


print("\n================================")
print("TREE GRID SEARCH")
print("================================")

print(
    "Best Parameters:",
    tree_grid.best_params_
)

print(
    "Best CV F1:",
    tree_grid.best_score_
)


best_tree = tree_grid.best_estimator_


# ============================================================
# 21. RANDOM FOREST
# ============================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(
    X_train_tree,
    y_train
)


# ============================================================
# 22. RANDOM FOREST PREDICTION
# ============================================================

y_pred_rf = rf_model.predict(
    X_test_tree
)


# ============================================================
# 23. RANDOM FOREST METRICS
# ============================================================

rf_accuracy = accuracy_score(
    y_test,
    y_pred_rf
)

rf_precision = precision_score(
    y_test,
    y_pred_rf
)

rf_recall = recall_score(
    y_test,
    y_pred_rf
)

rf_f1 = f1_score(
    y_test,
    y_pred_rf
)

rf_auc = roc_auc_score(
    y_test,
    rf_model.predict_proba(
        X_test_tree
    )[:, 1]
)


print("\n================================")
print("RANDOM FOREST")
print("================================")

print("Accuracy:", rf_accuracy)
print("Precision:", rf_precision)
print("Recall:", rf_recall)
print("F1:", rf_f1)
print("AUC:", rf_auc)


# ============================================================
# 24. RANDOM FOREST OVERFITTING
# ============================================================

rf_train_prediction = rf_model.predict(
    X_train_tree
)

rf_train_accuracy = accuracy_score(
    y_train,
    rf_train_prediction
)

print("\n================================")
print("RANDOM FOREST OVERFITTING")
print("================================")

print(
    "Train Accuracy:",
    rf_train_accuracy
)

print(
    "Test Accuracy:",
    rf_accuracy
)


# ============================================================
# 25. RANDOM FOREST GRID SEARCH
# ============================================================

rf_param_grid = {

    "n_estimators": [
        100,
        200
    ],

    "max_depth": [
        3,
        5,
        8,
        None
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}


rf_grid = GridSearchCV(

    estimator=RandomForestClassifier(
        random_state=42
    ),

    param_grid=rf_param_grid,

    cv=5,

    scoring="f1",

    n_jobs=-1
)


rf_grid.fit(
    X_train_tree,
    y_train
)


print("\n================================")
print("RANDOM FOREST GRID SEARCH")
print("================================")

print(
    "Best Parameters:",
    rf_grid.best_params_
)

print(
    "Best CV F1:",
    rf_grid.best_score_
)


best_rf = rf_grid.best_estimator_


# ============================================================
# 26. TUNED RANDOM FOREST
# ============================================================

y_pred_best_rf = best_rf.predict(
    X_test_tree
)


print("\n================================")
print("TUNED RANDOM FOREST")
print("================================")

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred_best_rf
    )
)

print(
    "Precision:",
    precision_score(
        y_test,
        y_pred_best_rf
    )
)

print(
    "Recall:",
    recall_score(
        y_test,
        y_pred_best_rf
    )
)

print(
    "F1:",
    f1_score(
        y_test,
        y_pred_best_rf
    )
)


# ============================================================
# 27. FEATURE IMPORTANCE
# ============================================================

feature_names = (
    tree_preprocessor
    .get_feature_names_out()
)

importances = (
    rf_model.feature_importances_
)

feature_importance = pd.DataFrame({

    "feature": feature_names,

    "importance": importances

})


feature_importance = (
    feature_importance
    .sort_values(
        by="importance",
        ascending=False
    )
)


print("\n================================")
print("FEATURE IMPORTANCE")
print("================================")

print(
    feature_importance
)


# ============================================================
# 28. FEATURE IMPORTANCE PLOT
# ============================================================

plt.figure(
    figsize=(10, 6)
)

sns.barplot(
    data=feature_importance,
    x="importance",
    y="feature"
)

plt.title(
    "Random Forest Feature Importance"
)

plt.show()


# ============================================================
# 29. ROC CURVE - RANDOM FOREST
# ============================================================

rf_probabilities = (
    rf_model
    .predict_proba(X_test_tree)[:, 1]
)


fpr, tpr, thresholds = roc_curve(
    y_test,
    rf_probabilities
)


print("\n================================")
print("ROC-AUC")
print("================================")

print(
    "ROC-AUC:",
    rf_auc
)


plt.figure(
    figsize=(8, 6)
)

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {rf_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve"
)

plt.legend()

plt.show()


# ============================================================
# 30. FINAL MODEL COMPARISON
# ============================================================

results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Accuracy": [
        logistic_accuracy,
        tree_accuracy,
        rf_accuracy
    ],

    "Precision": [
        logistic_precision,
        tree_precision,
        rf_precision
    ],

    "Recall": [
        logistic_recall,
        tree_recall,
        rf_recall
    ],

    "F1": [
        logistic_f1,
        tree_f1,
        rf_f1
    ],

    "AUC": [
        logistic_auc,
        tree_auc,
        rf_auc
    ]
})


print("\n================================")
print("FINAL MODEL COMPARISON")
print("================================")

print(
    results
)


# ============================================================
# 31. BEST MODEL BY F1
# ============================================================

best_model_row = results.loc[
    results["F1"].idxmax()
]


print("\n================================")
print("BEST MODEL BY F1")
print("================================")

print(
    best_model_row
)


# ============================================================
# 32. NEW PASSENGER PREDICTION
# ============================================================

new_passenger = pd.DataFrame({

    "pclass": [3],

    "sex": ["male"],

    "age": [25],

    "sibsp": [0],

    "parch": [0],

    "fare": [10],

    "embarked": ["S"]
})


# Use the same preprocessing
# used by the Decision Tree

new_passenger_processed = (
    tree_preprocessor.transform(
        new_passenger
    )
)


# Prediction

prediction = tree_model.predict(
    new_passenger_processed
)


# Probability

probability = tree_model.predict_proba(
    new_passenger_processed
)


print("\n================================")
print("NEW PASSENGER PREDICTION")
print("================================")

print(
    "Prediction:",
    prediction[0]
)

print(
    "Probability of survival:",
    probability[0][1]
)


if prediction[0] == 1:

    print(
        "Result: Passenger predicted to survive."
    )

else:

    print(
        "Result: Passenger predicted not to survive."
    )

#============================================================
# 33. SAVE MODEL AND PREPROCESSOR
#===========================================================


import joblib

joblib.dump(
    tree_model,
    "titanic_model.pkl"
)

joblib.dump(
    tree_preprocessor,
    "titanic_preprocessor.pkl"
)

print("Model saved successfully!")