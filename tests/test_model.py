
import joblib
import pandas as pd
from pathlib import Path

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


def test_trained_model_exists():
    """Check that the trained model file exists."""
    assert MODEL_PATH.exists()


def test_model_can_be_loaded():
    """Check that the saved model can be loaded."""
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_returns_valid_predictions():
    """Check that the model predicts valid churn outcomes."""
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 170.0
    }])

    prediction = model.predict(sample)

    assert prediction[0] in ["Yes", "No"]


def test_model_returns_valid_probabilities():
    """Check that churn probabilities are between 0 and 1."""
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 170.0
    }])

    probabilities = model.predict_proba(sample)

    assert probabilities.shape == (1, 2)
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
    assert abs(probabilities.sum() - 1.0) < 1e-9
