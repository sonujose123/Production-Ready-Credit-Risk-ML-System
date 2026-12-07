from fastapi.responses import FileResponse       
from fastapi.staticfiles import StaticFiles      
from pathlib import Path                
from typing import Literal, Optional     

import joblib                          
import numpy as np                      
import pandas as pd                    
import xgboost as xgb                   
from fastapi import FastAPI            
from pydantic import BaseModel, Field    

from src.common import CATEGORY_OPTIONS, LOSS_IF_DEFAULT, PROFIT_IF_REPAID, prepare   


BASE_DIR = Path(__file__).resolve().parent.parent          
bundle = joblib.load(BASE_DIR / "models" / "credit_model.joblib")   
model = bundle["model"]                                    
calibrator = bundle["calibrator"]                         
threshold = bundle["threshold"]                           
FEATURE_LABELS = {                                         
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


app = FastAPI(
    title="Credit Risk API",                               
    description="Predicts the probability that a loan applicant will default, and explains why.",
    version="1.0",
)


class Applicant(BaseModel):                               
    person_age: int = Field(..., ge=18, le=100, examples=[30])           
    person_income: int = Field(..., gt=0, le=10_000_000, examples=[60000])   
    person_home_ownership: Literal["MORTGAGE", "OTHER", "OWN", "RENT"]   
    person_emp_length: Optional[float] = Field(None, ge=0, le=60, examples=[5])   
    loan_intent: Literal["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: int = Field(..., ge=500, le=35_000, examples=[10000])     
    loan_int_rate: Optional[float] = Field(None, ge=0, le=30, examples=[11.5])
    cb_person_default_on_file: Literal["N", "Y"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60, examples=[5])



def to_table(applicant):
    data = applicant.model_dump()                         
    data["loan_percent_income"] = round(data["loan_amnt"] / data["person_income"], 2)   
    table = pd.DataFrame([data])                          
    table["person_emp_length"] = table["person_emp_length"].astype(float)   
    table["loan_int_rate"] = table["loan_int_rate"].astype(float)
    return prepare(table)                                  


@app.get("/health")                                        
def health():
    return {"status": "ok"}                               


@app.get("/options")
def options():
    return {
        "choices": CATEGORY_OPTIONS,                       
        "threshold": threshold,
        "loss_if_default": LOSS_IF_DEFAULT,
        "profit_if_repaid": PROFIT_IF_REPAID,
    }


@app.post("/predict")                                      
def predict(applicant: Applicant):                         
    X = to_table(applicant)                              

    raw = model.predict_proba(X)[0, 1]                     
    probability = float(np.clip(calibrator.predict([raw])[0], 0.001, 0.999))  
    decision = "APPROVE" if probability < threshold else "DECLINE"            

    if probability < 0.10:                                 
        risk_level = "Low"
    elif probability < 0.30:
        risk_level = "Medium"
    else:
        risk_level = "High"

    amount = applicant.loan_amnt
    expected_profit = (1 - probability) * PROFIT_IF_REPAID * amount - probability * LOSS_IF_DEFAULT * amount
  

    contributions = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[0]
    
    impacts = pd.Series(contributions[:-1], index=X.columns)               
    biggest = impacts.sort_values(key=abs, ascending=False).head(6)       

    reasons = []                                         
    for feature, impact in biggest.items():
        value = X.iloc[0][feature]                         
        if pd.isna(value):                                
            value = None
        elif hasattr(value, "item"):                      
            value = value.item()
        reasons.append({
            "feature": feature,
            "label": FEATURE_LABELS[feature],
            "value": value,
            "impact": round(float(impact), 3),
            "direction": "raises risk" if impact > 0 else "lowers risk",
        })

    return {                                               
        "default_probability": round(probability, 4),
        "risk_level": risk_level,
        "decision": decision,
        "threshold": threshold,
        "expected_profit_if_approved": round(expected_profit, 2),
        "reasons": reasons,
    }

@app.get("/", include_in_schema=False)           
def home():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")  


app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")   
