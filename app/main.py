from fastapi.responses import FileResponse        # Lets an endpoint return a file
from fastapi.staticfiles import StaticFiles       # Serves a whole folder of files
from pathlib import Path                 # File paths that work on any computer
from typing import Literal, Optional     # Literal = "must be exactly one of these values"; Optional = "may be left out"

import joblib                            # Loads the saved model file
import numpy as np                       # Number tools
import pandas as pd                      # Tables
import xgboost as xgb                    # Used to ask XGBoost for SHAP values
from fastapi import FastAPI              # The web framework
from pydantic import BaseModel, Field    # Describes and checks the data the API receives

from src.common import CATEGORY_OPTIONS, LOSS_IF_DEFAULT, PROFIT_IF_REPAID, prepare   # Shared settings and the same prepare() used in training

# ---------- 1. Load the saved model once, when the app starts ----------
BASE_DIR = Path(__file__).resolve().parent.parent          # This file -> app folder -> project root
bundle = joblib.load(BASE_DIR / "models" / "credit_model.joblib")   # Loading once is much faster than loading on every request
model = bundle["model"]                                    # The XGBoost model
calibrator = bundle["calibrator"]                          # The probability corrector from Step 5
threshold = bundle["threshold"]                            # The approval cutoff from Step 6

FEATURE_LABELS = {                                         # Friendly names for the UI
    "person_age": "Age",
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length (years)",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan as share of income",
    "cb_person_default_on_file": "Prior default on file",
    "cb_person_cred_hist_length": "Credit history length (years)",
}

# ---------- 2. Create the app ----------
app = FastAPI(
    title="Credit Risk API",                               # Shown at the top of the /docs page
    description="Predicts the probability that a loan applicant will default, and explains why.",
    version="1.0",
)


# ---------- 3. Describe the data the API expects ----------
class Applicant(BaseModel):                                # A "class" here is just a checklist of fields and rules
    person_age: int = Field(..., ge=18, le=100, examples=[30])           # ... = required; ge = at least; le = at most
    person_income: int = Field(..., gt=0, le=10_000_000, examples=[60000])   # gt = greater than
    person_home_ownership: Literal["MORTGAGE", "OTHER", "OWN", "RENT"]   # Only these four values are accepted
    person_emp_length: Optional[float] = Field(None, ge=0, le=60, examples=[5])   # None = may be left out
    loan_intent: Literal["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: int = Field(..., ge=500, le=35_000, examples=[10000])     # The model has only seen loans up to $35,000
    loan_int_rate: Optional[float] = Field(None, ge=0, le=30, examples=[11.5])
    cb_person_default_on_file: Literal["N", "Y"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60, examples=[5])


# ---------- 4. Small helper: turn the request into a one-row table ----------
def to_table(applicant):
    data = applicant.model_dump()                          # The request as a plain dictionary
    data["loan_percent_income"] = round(data["loan_amnt"] / data["person_income"], 2)   # Computed here, rounded like the training data
    table = pd.DataFrame([data])                           # A table with exactly one row
    table["person_emp_length"] = table["person_emp_length"].astype(float)   # Turns "left out" (None) into a proper missing number
    table["loan_int_rate"] = table["loan_int_rate"].astype(float)
    return prepare(table)                                  # Same preparation as training: right columns, text marked as categories


# ---------- 5. The endpoints ----------
@app.get("/health")                                        # "@app.get" means: answer GET requests to this address
def health():
    return {"status": "ok"}                                # FastAPI converts this dictionary to JSON


@app.get("/options")
def options():
    return {
        "choices": CATEGORY_OPTIONS,                       # The dropdown choices for the UI
        "threshold": threshold,
        "loss_if_default": LOSS_IF_DEFAULT,
        "profit_if_repaid": PROFIT_IF_REPAID,
    }


@app.post("/predict")                                      # POST = the caller sends data to us
def predict(applicant: Applicant):                         # FastAPI checks the incoming JSON against the Applicant rules first
    X = to_table(applicant)                                # One-row table in the model's format

    raw = model.predict_proba(X)[0, 1]                     # Raw default probability ([0, 1] = first row, "default" column)
    probability = float(np.clip(calibrator.predict([raw])[0], 0.001, 0.999))   # Corrected probability, never exactly 0% or 100%
    decision = "APPROVE" if probability < threshold else "DECLINE"            # The rule from Step 6

    if probability < 0.10:                                 # Simple risk labels for the UI
        risk_level = "Low"
    elif probability < 0.30:
        risk_level = "Medium"
    else:
        risk_level = "High"

    amount = applicant.loan_amnt
    expected_profit = (1 - probability) * PROFIT_IF_REPAID * amount - probability * LOSS_IF_DEFAULT * amount
    # Average outcome if approved: the chance of repayment times the profit, minus the chance of default times the loss

    contributions = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[0]
    # SHAP values for this applicant, as in Step 7 (the last number is the base value)
    impacts = pd.Series(contributions[:-1], index=X.columns)               # Label each contribution with its feature name
    biggest = impacts.sort_values(key=abs, ascending=False).head(6)        # The six largest impacts, up or down

    reasons = []                                           # Will hold one dictionary per reason
    for feature, impact in biggest.items():
        value = X.iloc[0][feature]                         # This applicant's value for the feature
        if pd.isna(value):                                 # A missing value is reported as None (null in JSON)
            value = None
        elif hasattr(value, "item"):                       # Convert numpy numbers to plain Python numbers for JSON
            value = value.item()
        reasons.append({
            "feature": feature,
            "label": FEATURE_LABELS[feature],
            "value": value,
            "impact": round(float(impact), 3),
            "direction": "raises risk" if impact > 0 else "lowers risk",
        })

    return {                                               # The reply the UI will receive
        "default_probability": round(probability, 4),
        "risk_level": risk_level,
        "decision": decision,
        "threshold": threshold,
        "expected_profit_if_approved": round(expected_profit, 2),
        "reasons": reasons,
    }

@app.get("/", include_in_schema=False)           # The home page address; hidden from the /docs page
def home():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")   # Send the UI file to the browser


app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")   # Serve anything else in app/static (images later)