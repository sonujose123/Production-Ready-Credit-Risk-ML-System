import pandas as pd                          
import pytest                                
from fastapi.testclient import TestClient    

from app.main import app                     
from src.common import CATEGORY_OPTIONS, FEATURES, prepare   

client = TestClient(app)                     

LOW_RISK = {                                 
    "person_age": 35, "person_income": 90000, "person_home_ownership": "MORTGAGE",
    "person_emp_length": 8, "loan_intent": "HOMEIMPROVEMENT", "loan_grade": "A",
    "loan_amnt": 8000, "loan_int_rate": 7.5, "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 10,
}
HIGH_RISK = {                                
    "person_age": 22, "person_income": 25000, "person_home_ownership": "RENT",
    "person_emp_length": 1, "loan_intent": "MEDICAL", "loan_grade": "E",
    "loan_amnt": 15000, "loan_int_rate": 17.5, "cb_person_default_on_file": "Y",
    "cb_person_cred_hist_length": 2,
}


def test_health():                          
    response = client.get("/health")         
    assert response.status_code == 200       
    assert response.json() == {"status": "ok"}


def test_options_lists_all_choices():
    data = client.get("/options").json()
    assert data["choices"] == CATEGORY_OPTIONS   
    assert 0 < data["threshold"] < 1             


def test_low_risk_applicant_is_approved():
    result = client.post("/predict", json=LOW_RISK).json()   
    assert result["decision"] == "APPROVE"
    assert result["default_probability"] < 0.10


def test_high_risk_applicant_is_declined():
    result = client.post("/predict", json=HIGH_RISK).json()
    assert result["decision"] == "DECLINE"
    assert result["default_probability"] > result["threshold"]


def test_probability_is_between_0_and_1():
    for applicant in (LOW_RISK, HIGH_RISK):                  
        probability = client.post("/predict", json=applicant).json()["default_probability"]
        assert 0 <= probability <= 1


def test_high_risk_scores_higher_than_low_risk():            
    low = client.post("/predict", json=LOW_RISK).json()["default_probability"]
    high = client.post("/predict", json=HIGH_RISK).json()["default_probability"]
    assert high > low


def test_reasons_are_returned():
    reasons = client.post("/predict", json=HIGH_RISK).json()["reasons"]
    assert len(reasons) == 6                                 
    assert set(reasons[0]) == {"feature", "label", "value", "impact", "direction"}   


def test_optional_fields_can_be_left_out():
    body = dict(LOW_RISK, person_emp_length=None, loan_int_rate=None)  
    response = client.post("/predict", json=body)
    assert response.status_code == 200


@pytest.mark.parametrize("field, bad_value", [               
    ("person_age", 5),
    ("loan_grade", "Z"),
    ("loan_amnt", 1_000_000),
    ("person_home_ownership", "CASTLE"),
])
def test_invalid_values_are_rejected(field, bad_value):
    body = dict(LOW_RISK, **{field: bad_value})              
    assert client.post("/predict", json=body).status_code == 422   


def test_missing_required_field_is_rejected():
    body = {k: v for k, v in LOW_RISK.items() if k != "person_income"}   
    assert client.post("/predict", json=body).status_code == 422


def test_prepare_keeps_columns_and_category_choices():
    table = pd.DataFrame([dict(LOW_RISK, loan_percent_income=0.09)])   
    X = prepare(table)
    assert list(X.columns) == FEATURES                                  
    assert list(X["loan_grade"].cat.categories) == CATEGORY_OPTIONS["loan_grade"]   
