import pandas as pd

import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

data = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

print("\nORIGINAL DATASET SHAPE")
print(data.shape)

data = data.drop(columns=["customerID"])

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

data["TotalCharges"] = data["TotalCharges"].fillna(0)

print("\nDATASET SHAPE AFTER CLEANING")
print(data.shape)

print("\nTOTAL CHARGES DATA TYPE")
print(data["TotalCharges"].dtype)

print("\nTOTAL MISSING VALUES")
print(data.isnull().sum().sum())

y = data["Churn"]

X = data.drop(columns=["Churn"])


print("\nFEATURES SHAPE")
print(X.shape)


print("\nTARGET SHAPE")
print(y.shape)

print("\nFIRST FIVE TARGET VALUES")
print(y.head())

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["str", "object"]
).columns.tolist()

print("\nNUMERICAL FEATURES")
print(numerical_features)

print("\nCATEGORICAL FEATURES")
print(categorical_features)

print("\nNUMBER OF NUMERICAL FEATURES")
print(len(numerical_features))

print("\nNUMBER OF CATEGORICAL FEATURES")
print(len(categorical_features))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTRAINING FEATURES SHAPE")
print(X_train.shape)

print("\nTESTING FEATURES SHAPE")
print(X_test.shape)

print("\nTRAINING TARGET SHAPE")
print(y_train.shape)

print("\nTESTING TARGET SHAPE")
print(y_test.shape)

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("\nPREPROCESSING PIPELINE CREATED SUCCESSFULLY")


logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nLOGISTIC REGRESSION PIPELINE CREATED SUCCESSFULLY")


logistic_model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION MODEL")
print("Model training completed successfully.")

y_pred = logistic_model.predict(X_test)


print("\nFIRST TEN CUSTOMER CHURN PREDICTIONS")
print(y_pred[:10])


print("\nFIRST TEN ACTUAL CUSTOMER OUTCOMES")
print(y_test.iloc[:10].values)

accuracy = accuracy_score(y_test, y_pred)


print("\nLOGISTIC REGRESSION MODEL ACCURACY")
print(f"{accuracy * 100:.2f}%")

print("\nLOGISTIC REGRESSION CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["No", "Yes"]
)


print("\nLOGISTIC REGRESSION CONFUSION MATRIX")
print(cm)

random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

print("\nRANDOM FOREST PIPELINE CREATED SUCCESSFULLY")

random_forest_model.fit(X_train, y_train)

print("\nRANDOM FOREST MODEL")
print("Model training completed successfully.")

rf_pred = random_forest_model.predict(X_test)


print("\nFIRST TEN RANDOM FOREST PREDICTIONS")
print(rf_pred[:10])


rf_accuracy = accuracy_score(y_test, rf_pred)


logistic_report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

logistic_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "churn_precision": logistic_report["Yes"]["precision"],
    "churn_recall": logistic_report["Yes"]["recall"],
    "churn_f1_score": logistic_report["Yes"]["f1-score"]
}

rf_report = classification_report(
    y_test,
    rf_pred,
    output_dict=True
)

model_metrics = {
    "accuracy": rf_accuracy,
    "churn_precision": rf_report["Yes"]["precision"],
    "churn_recall": rf_report["Yes"]["recall"],
    "churn_f1_score": rf_report["Yes"]["f1-score"]
}

with open("models/model_metrics.json", "w") as file:
    json.dump(model_metrics, file, indent=4)

print("\nMODEL EVALUATION METRICS SAVED SUCCESSFULLY")

comparison_metrics = {
    "Logistic Regression": logistic_metrics,
    "Random Forest": model_metrics
}

with open("models/model_comparison.json", "w") as file:
    json.dump(comparison_metrics, file, indent=4)

print("\nMODEL COMPARISON METRICS SAVED SUCCESSFULLY")


print("\nRANDOM FOREST MODEL ACCURACY")
print(f"{rf_accuracy * 100:.2f}%")


print("\nRANDOM FOREST CLASSIFICATION REPORT")
print(classification_report(y_test, rf_pred))

rf_cm = confusion_matrix(
    y_test,
    rf_pred,
    labels=["No", "Yes"]
)

print("\nRANDOM FOREST CONFUSION MATRIX")
print(rf_cm)



confusion_data = {
    "matrix": rf_cm.tolist(),
    "labels": ["No", "Yes"]
}

with open("models/confusion_matrix.json", "w") as file:
    json.dump(confusion_data, file, indent=4)

print("\nCONFUSION MATRIX SAVED SUCCESSFULLY")


feature_names = (
    random_forest_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    random_forest_model
    .named_steps["classifier"]
    .feature_importances_
)

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_json(
    "models/feature_importance.json",
    orient="records",
    indent=4
)

print("\nFEATURE IMPORTANCE DATA SAVED SUCCESSFULLY")


print("\nTOP 10 MOST IMPORTANT FEATURES")
print(feature_importance.head(10))
import matplotlib.pyplot as plt


top_features = feature_importance.head(10).sort_values(
    by="Importance",
    ascending=True
)


plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 10 Customer Churn Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Customer Features")

plt.tight_layout()


plt.savefig("docs/feature_importance_random_forest.png")


plt.show()

print("\nFEATURE IMPORTANCE CHART SAVED SUCCESSFULLY")

rf_probabilities = random_forest_model.predict_proba(X_test)


churn_index = list(
    random_forest_model.named_steps["classifier"].classes_
).index("Yes")

churn_probabilities = rf_probabilities[:, churn_index]

print("\nFIRST TEN CUSTOMER CHURN PROBABILITIES")

print(
    (churn_probabilities[:10] * 100).round(2)
)

risk_categories = []

for probability in churn_probabilities:

    if probability < 0.30:
        risk_categories.append("Low")

    elif probability < 0.60:
        risk_categories.append("Medium")

    else:
        risk_categories.append("High")



print("\nFIRST TEN CUSTOMER RISK CATEGORIES")
print(risk_categories[:10])



risk_distribution = pd.Series(
    risk_categories
).value_counts()


print("\nCUSTOMER CHURN RISK DISTRIBUTION")
print(risk_distribution)

joblib.dump(
    random_forest_model,
    "models/customer_churn_model.joblib"
)

print("\nRANDOM FOREST MODEL SAVED SUCCESSFULLY")


loaded_model = joblib.load(
    "models/customer_churn_model.joblib"
)

print("\nSAVED MODEL LOADED SUCCESSFULLY")

loaded_predictions = loaded_model.predict(X_test)

print("\nFIRST FIVE PREDICTIONS FROM LOADED MODEL")
print(loaded_predictions[:5])