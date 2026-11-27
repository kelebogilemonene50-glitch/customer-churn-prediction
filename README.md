# Customer Churn Prediction System

## Project Overview

The Customer Churn Prediction System is a machine-learning project designed to analyse customer behaviour and identify customers who are likely to leave a telecommunications service provider.

The system uses historical customer data to train classification models, estimate churn probabilities, classify customers into risk categories, and present analytical results through an interactive Streamlit dashboard.

## Dashboard Preview

![Customer Churn Dashboard](docs/customer_churn_dashboard_walkthrough.png)

## Project Objectives

- Analyse customer characteristics and churn patterns.
- Prepare and transform raw customer data for machine learning.
- Train and evaluate classification algorithms.
- Compare Logistic Regression and Random Forest.
- Predict customer churn probabilities.
- Classify customers into Low, Medium, and High risk categories.
- Present analytical findings through an interactive dashboard.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine-learning models and preprocessing |
| Matplotlib | Data visualisation |
| Seaborn | Exploratory data analysis |
| Streamlit | Interactive dashboard |
| Joblib | Model persistence |
| Pytest | Automated testing |
| Git and GitHub | Version control |

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- Original records: 7,043
- Original columns: 21
- Target variable: `Churn`
- Target classes: `Yes` and `No`

The dataset contains customer information such as tenure, contract type, internet service, payment method, monthly charges, and total charges.

**Dataset source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)

## Data Preparation

The preprocessing workflow includes:

1. Removing the customer ID column.
2. Converting `TotalCharges` into a numerical data type.
3. Handling missing total-charge values.
4. Separating input features from the target variable.
5. Identifying numerical and categorical features.
6. Splitting the data into training and testing sets.
7. Applying numerical scaling and categorical encoding through Scikit-learn pipelines.

The dataset was divided into:
- Training data: 80%
- Testing data: 20%

A stratified split was used to preserve the target-class distribution.

The preprocessing pipelines were fitted using training data to help prevent data leakage.

## Exploratory Data Analysis

Exploratory analysis was performed to investigate customer churn patterns, including:

- Overall churn distribution.
- Churn by contract type.
- Average customer tenure.
- Monthly charges by churn status.
- Churn by payment method.
- Churn by internet service.
- Churn across customer tenure groups.

Visualisations generated during this stage are available in the `docs/` directory.

## Machine Learning Models

Two classification algorithms were trained and evaluated.

### 1. Logistic Regression

Used as a classification model and baseline for comparison.

### 2. Random Forest

An ensemble learning algorithm trained using 100 decision trees and balanced class weights.

Both models were evaluated using the same held-out testing dataset.

## Model Evaluation

| Evaluation Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.55% | 77.00% |
| Churn Precision | 66% | 56% |
| Churn Recall | 56% | 63% |
| Churn F1-Score | 0.60 | 0.59 |

Random Forest achieved higher churn recall, identifying a larger proportion of customers who actually left. Logistic Regression achieved higher accuracy, precision, and F1-score.

Random Forest was selected for the interactive dashboard because identifying a larger proportion of customers who churn is an important objective of this project.

## Customer Risk Classification

The Random Forest model estimates the probability of customer churn.

The project uses the following risk thresholds:

| Risk Category | Churn Probability |
|---|---|
| Low | Below 30% |
| Medium | 30% to below 60% |
| High | 60% or higher |

These thresholds are project-defined and can be adjusted depending on business requirements.

## Interactive Dashboard

The Streamlit dashboard provides:

- Customer churn prediction metrics.
- Customer risk distribution.
- Contract and internet-service filters.
- Customer churn analysis.
- Customer churn probability distribution.
- Individual customer churn predictions.
- Machine-learning model performance metrics.
- Random Forest confusion matrix heatmap.
- Logistic Regression and Random Forest comparison.
- Random Forest feature importance visualisation.

## Automated Testing

The project includes automated tests using Pytest to verify:

- The trained model file exists.
- The model can be loaded successfully.
- The model returns valid churn predictions.
- The model returns valid probability estimates.

The test suite contains four tests.

Run the tests using:

```bash
python -m pytest tests/test_model.py -v
```

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
│
├── dashboard/
│   └── app.py
│
├── docs/
│   ├── customer_churn_dashboard_walkthrough.png
│   └── [EDA and feature importance charts]
│
├── models/
│   ├── model_metrics.json
│   ├── model_comparison.json
│   ├── confusion_matrix.json
│   └── feature_importance.json
│
├── src/
│   ├── inspect_data.py
│   ├── exploratory_analysis.py
│   ├── data_preprocessing.py
│   └── train_model.py
│
├── tests/
│   └── test_model.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

The trained `.joblib` model is generated locally and excluded from Git through `.gitignore`.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/kelebogilemonene50-glitch/customer-churn-prediction.git
```

### 2. Navigate into the project directory

```bash
cd customer-churn-prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Train the machine-learning models

```bash
python src/train_model.py
```

This generates the trained model and evaluation files required by the dashboard.

### 7. Run the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your web browser.

### 8. Run automated tests

```bash
python -m pytest tests/test_model.py -v
```

## Future Improvements

Potential future enhancements include:

- Hyperparameter tuning to improve model performance.
- Further evaluation of class imbalance handling.
- Testing additional classification algorithms.
- Improving model explainability.
- Deploying the dashboard to a cloud platform.

## Author

Developed as a machine-learning portfolio project to demonstrate skills in Python programming, data analysis, machine learning, model evaluation, automated testing, and interactive dashboard development.