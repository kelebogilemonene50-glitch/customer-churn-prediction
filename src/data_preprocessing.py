import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import matplotlib.pyplot as plt
data = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
print("\nORIGINAL DATASET SHAPE")
print(data.shape)
data = data.drop(columns=["customerID"])
print("\nDATASET SHAPE AFTER REMOVING CUSTOMER ID")
print(data.shape)

print("\nDATA TYPES BEFORE ENCODING")
print(data.dtypes)

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
).fillna(0)

print("\nTOTAL CHARGES DATA TYPE")
print(data["TotalCharges"].dtype)
print("\nMISSING TOTAL CHARGES")
print(data["TotalCharges"].isnull().sum())
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

categorical_columns = data.select_dtypes(
    include=["str", "object"]
).columns

print("\nCATEGORICAL COLUMNS")
print(categorical_columns.tolist())

y = data["Churn"]


X = data.drop(columns=["Churn"])

print("\nFEATURES SHAPE")
print(X.shape)

print("\nTARGET SHAPE")
print(y.shape)

y = y.map({
    "No": 0,
    "Yes": 1
})


print("\nTARGET VARIABLE AFTER ENCODING")
print(y.value_counts())

X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)


print("\nFEATURES SHAPE AFTER ENCODING")
print(X.shape)


print("\nFIRST FIVE ENCODED RECORDS")
print(X.head())
print("\nDATA TYPES AFTER ENCODING")
print(X.dtypes.value_counts())

print("\nMISSING VALUES AFTER ENCODING")
print(X.isnull().sum().sum())

print("\nFINAL FEATURES SHAPE")
print(X.shape)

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


print("\nTRAINING CHURN DISTRIBUTION")
print(y_train.value_counts(normalize=True) * 100)


print("\nTESTING CHURN DISTRIBUTION")
print(y_test.value_counts(normalize=True) * 100)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])


model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION MODEL")
print("Model training completed successfully.")

y_pred = model.predict(X_test)


print("\nFIRST TEN CUSTOMER CHURN PREDICTIONS")
print(y_pred[:10])


print("\nFIRST TEN ACTUAL CUSTOMER OUTCOMES")
print(y_test.iloc[:10].values)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print(f"{accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))


print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)


random_forest.fit(X_train, y_train)

print("\nRANDOM FOREST MODEL")
print("Model training completed successfully.")

rf_predictions = random_forest.predict(X_test)


rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\nRANDOM FOREST ACCURACY")
print(f"{rf_accuracy * 100:.2f}%")


print("\nRANDOM FOREST CLASSIFICATION REPORT")
print(classification_report(y_test, rf_predictions))

print("\nRANDOM FOREST CONFUSION MATRIX")
print(confusion_matrix(y_test, rf_predictions))

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest.feature_importances_
})


feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\nTOP TEN FEATURES INFLUENCING CUSTOMER CHURN")
print(feature_importance.head(10))

top_features = feature_importance.head(10)


plt.figure(figsize=(12, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)


plt.gca().invert_yaxis()


plt.title("Top 10 Features Influencing Customer Churn")
plt.xlabel("Feature Importance")
plt.ylabel("Customer Features")


plt.tight_layout()


plt.savefig("docs/feature_importance.png")

plt.show()

print("\nFEATURE IMPORTANCE CHART SAVED SUCCESSFULLY")

churn_probabilities = random_forest.predict_proba(X_test)


churn_risk = churn_probabilities[:, 1]


prediction_results = pd.DataFrame({
    "Actual Churn": y_test.values,
    "Predicted Churn": rf_predictions,
    "Churn Probability": churn_risk
})


print("\nCUSTOMER CHURN RISK PREDICTIONS")
print(prediction_results.head(10))

def classify_risk(probability):

    if probability >= 0.60:
        return "High Risk"

    elif probability >= 0.30:
        return "Medium Risk"

    else:
        return "Low Risk"



prediction_results["Risk Category"] = prediction_results[
    "Churn Probability"
].apply(classify_risk)


print("\nCUSTOMER CHURN RISK CATEGORIES")
print(prediction_results.head(10))


print("\nCUSTOMER RISK DISTRIBUTION")
print(prediction_results["Risk Category"].value_counts())