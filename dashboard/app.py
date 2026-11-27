
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
CONFUSION_PATH = BASE_DIR / "models" / "confusion_matrix.json"
COMPARISON_PATH = BASE_DIR / "models" / "model_comparison.json"
FEATURE_IMPORTANCE_PATH = (
    BASE_DIR / "models" / "feature_importance.json"
)


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


st.title("Customer Churn Prediction Dashboard")

st.write(
    "An interactive machine-learning dashboard "
    "for analysing customer churn and identifying "
    "customers at risk of leaving."
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    import json

    with open(METRICS_PATH, "r") as file:
        return json.load(file)

@st.cache_data
def load_confusion_matrix():
    import json

    with open(CONFUSION_PATH, "r") as file:
        return json.load(file)
       
@st.cache_data
def load_comparison():
    import json

    with open(COMPARISON_PATH, "r") as file:
        return json.load(file)
     
@st.cache_data
def load_feature_importance():
    return pd.read_json(FEATURE_IMPORTANCE_PATH)

data = load_data()
model = load_model()
metrics = load_metrics()
confusion_data = load_confusion_matrix()
comparison_data = load_comparison()
feature_importance_data = load_feature_importance()

customer_ids = data["customerID"]

X = data.drop(columns=["customerID", "Churn"])


X["TotalCharges"] = pd.to_numeric(
    X["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
).fillna(0)


predictions = model.predict(X)


probabilities = model.predict_proba(X)


churn_index = list(
    model.named_steps["classifier"].classes_
).index("Yes")

churn_probabilities = probabilities[:, churn_index]

risk_categories = []

for probability in churn_probabilities:

    if probability < 0.30:
        risk_categories.append("Low")

    elif probability < 0.60:
        risk_categories.append("Medium")

    else:
        risk_categories.append("High")


data["Predicted_Churn"] = predictions

data["Churn_Probability"] = churn_probabilities

data["Risk_Category"] = risk_categories



st.sidebar.title("Dashboard Filters")

st.sidebar.write("Filter the customer data below.")


contract_options = ["All"] + sorted(data["Contract"].unique().tolist())

selected_contract = st.sidebar.selectbox(
    "Contract Type",
    contract_options
)


internet_options = ["All"] + sorted(data["InternetService"].unique().tolist())

selected_internet = st.sidebar.selectbox(
    "Internet Service",
    internet_options
)


risk_options = ["All", "Low", "Medium", "High"]

selected_risk = st.sidebar.selectbox(
    "Customer Risk",
    risk_options
)


filtered_data = data.copy()


if selected_contract != "All":
    filtered_data = filtered_data[
        filtered_data["Contract"] == selected_contract
    ]


if selected_internet != "All":
    filtered_data = filtered_data[
        filtered_data["InternetService"] == selected_internet
    ]


if selected_risk != "All":
    filtered_data = filtered_data[
        filtered_data["Risk_Category"] == selected_risk
    ]



st.sidebar.divider()

st.sidebar.metric(
    "Filtered Customers",
    len(filtered_data)
)






st.subheader("Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Customers", len(data))

with col2:
    st.metric("Dataset Columns", len(data.columns))


st.success("Dataset and trained model loaded successfully.")


st.subheader("Customer Churn Predictions")

total_customers = len(data)

predicted_churn = (data["Predicted_Churn"] == "Yes").sum()

high_risk = (data["Risk_Category"] == "High").sum()

medium_risk = (data["Risk_Category"] == "Medium").sum()

low_risk = (data["Risk_Category"] == "Low").sum()


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", total_customers)

with col2:
    st.metric("Predicted Churn", predicted_churn)

with col3:
    st.metric("High-Risk Customers", high_risk)

with col4:
    st.metric("Low-Risk Customers", low_risk)



st.subheader("Customer Risk Distribution")

risk_summary = pd.Series(
    data["Risk_Category"]
).value_counts()

st.bar_chart(risk_summary)

st.subheader("Actual Customer Churn by Contract Type")

contract_churn = (
    filtered_data
    .groupby(["Contract", "Churn"])
    .size()
    .unstack(fill_value=0)
)

st.bar_chart(contract_churn)

st.subheader("Actual Churn Rate by Contract Type")

contract_churn_rate = (
    filtered_data
    .groupby("Contract")["Churn"]
    .apply(lambda values: (values == "Yes").mean() * 100)
)

st.bar_chart(contract_churn_rate)

# Display individual customer information

st.subheader("Customer Risk Details")

# Select the columns to display
customer_table = filtered_data[
    [
        "customerID",
        "Contract",
        "InternetService",
        "tenure",
        "MonthlyCharges",
        "Churn",
        "Predicted_Churn",
        "Churn_Probability",
        "Risk_Category"
    ]
].copy()

# Convert churn probability into a percentage
customer_table["Churn_Probability"] = (
    customer_table["Churn_Probability"] * 100
).round(2)

# Rename columns for presentation
customer_table = customer_table.rename(columns={
    "customerID": "Customer ID",
    "InternetService": "Internet Service",
    "MonthlyCharges": "Monthly Charges",
    "Predicted_Churn": "Predicted Churn",
    "Churn_Probability": "Churn Probability (%)",
    "Risk_Category": "Risk Category"
})


st.dataframe(
    customer_table,
    use_container_width=True,
    hide_index=True
)


st.caption(
    f"Displaying {len(customer_table):,} customer records."
)




st.subheader("Customer Churn Probability Distribution")

st.write(
    "Distribution of model-estimated churn probabilities "
    "across the filtered customer records."
)


probability_ranges = pd.cut(
    filtered_data["Churn_Probability"],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    labels=[
        "0–20%",
        "20–40%",
        "40–60%",
        "60–80%",
        "80–100%"
    ],
    include_lowest=True
)


probability_distribution = (
    probability_ranges
    .value_counts()
    .sort_index()
)


st.bar_chart(probability_distribution)




st.subheader("Customer Risk Details")


customer_table = filtered_data[
    [
        "customerID",
        "Contract",
        "InternetService",
        "tenure",
        "MonthlyCharges",
        "Churn",
        "Predicted_Churn",
        "Churn_Probability",
        "Risk_Category"
    ]
].copy()


customer_table["Churn_Probability"] = (
    customer_table["Churn_Probability"] * 100
).round(2)

customer_table = customer_table.rename(columns={
    "customerID": "Customer ID",
    "InternetService": "Internet Service",
    "MonthlyCharges": "Monthly Charges",
    "Predicted_Churn": "Predicted Churn",
    "Churn_Probability": "Churn Probability (%)",
    "Risk_Category": "Risk Category"
})


st.dataframe(
    customer_table,
    use_container_width=True,
    hide_index=True
)


st.caption(
    f"Displaying {len(customer_table):,} customer records."
)




with st.form("customer_prediction_form"):

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    with col2:
        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=2000.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=100000.0,
        value=840.0
    )

    submit_prediction = st.form_submit_button(
        "Predict Customer Churn"
    )


# Process the customer prediction form

if submit_prediction:

    # Collect the customer's information
    customer_input = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    
    prediction = model.predict(customer_input)[0]

   
    prediction_probabilities = model.predict_proba(customer_input)

    churn_index = list(
        model.named_steps["classifier"].classes_
    ).index("Yes")

    churn_probability = prediction_probabilities[0][churn_index]

   
    if churn_probability < 0.30:
        risk = "Low"

    elif churn_probability < 0.60:
        risk = "Medium"

    else:
        risk = "High"

    
    st.divider()

    st.subheader("Customer Prediction Results")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric("Predicted Churn", prediction)

    with result_col2:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with result_col3:
        st.metric("Risk Category", risk)

    
    if prediction == "Yes":
        st.warning(
            "The model predicts that this customer may leave."
        )
    else:
        st.success(
            "The model predicts that this customer is likely to stay."
        )


st.divider()

st.header("Machine Learning Model Performance")
st.divider()

st.subheader("Random Forest Confusion Matrix")

confusion_matrix_values = confusion_data["matrix"]
class_labels = confusion_data["labels"]

fig, ax = plt.subplots(figsize=(7, 5))

heatmap = ax.imshow(
    confusion_matrix_values,
    cmap="Blues"
)

ax.set_title("Random Forest Confusion Matrix")
ax.set_xlabel("Predicted Outcome")
ax.set_ylabel("Actual Outcome")

ax.set_xticks(range(len(class_labels)))
ax.set_xticklabels(class_labels)

ax.set_yticks(range(len(class_labels)))
ax.set_yticklabels(class_labels)

for row in range(len(class_labels)):
    for column in range(len(class_labels)):
        ax.text(
            column,
            row,
            confusion_matrix_values[row][column],
            ha="center",
            va="center",
            color="black",
            fontsize=13
        )

fig.colorbar(heatmap, ax=ax)

st.pyplot(fig)

plt.close(fig)
st.divider()

st.header("Machine Learning Model Comparison")

st.write(
    "Comparison of Logistic Regression and Random Forest "
    "using the same testing dataset."
)

comparison_df = pd.DataFrame(comparison_data).T

comparison_df = comparison_df.rename(columns={
    "accuracy": "Accuracy",
    "churn_precision": "Churn Precision",
    "churn_recall": "Churn Recall",
    "churn_f1_score": "Churn F1-Score"
})

comparison_df = comparison_df * 100

comparison_df = comparison_df.round(2)

st.dataframe(
    comparison_df,
    use_container_width=True
)

st.divider()

st.header("Customer Churn Feature Importance")

st.write(
    "The chart below shows the features that contributed "
    "most to the Random Forest model's predictions."
)

top_features = (
    feature_importance_data
    .sort_values(by="Importance", ascending=False)
    .head(10)
    .sort_values(by="Importance", ascending=True)
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    top_features["Feature"],
    top_features["Importance"]
)

ax.set_title("Top 10 Features Influencing Model Predictions")
ax.set_xlabel("Feature Importance Score")
ax.set_ylabel("Customer Features")

plt.tight_layout()

st.pyplot(fig)

plt.close(fig)



st.write(
    "The following metrics evaluate the Random Forest "
    "model using a separate testing dataset."
)

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

with metric2:
    st.metric(
        "Churn Precision",
        f"{metrics['churn_precision'] * 100:.2f}%"
    )

with metric3:
    st.metric(
        "Churn Recall",
        f"{metrics['churn_recall'] * 100:.2f}%"
    )

with metric4:
    st.metric(
        "Churn F1-Score",
        f"{metrics['churn_f1_score']:.2f}"
    )

st.info(
    "The model's evaluation metrics are loaded automatically "
    "from the saved model evaluation results."
)



