import pandas as pd                                     
from sklearn.model_selection import train_test_split    
TARGET = "loan_status"          

NUMBER_COLUMNS = [             
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORY_OPTIONS = {            
    "person_home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent": ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
    "cb_person_default_on_file": ["N", "Y"],
}

FEATURES = NUMBER_COLUMNS + list(CATEGORY_OPTIONS)   

LOSS_IF_DEFAULT = 0.60          
PROFIT_IF_REPAID = 0.10         


def prepare(df):                                         
    X = df[FEATURES].copy()                             
    for column, options in CATEGORY_OPTIONS.items():     
        X[column] = pd.Categorical(X[column], categories=options)  
    return X                                             


def load_and_split():
    df = pd.read_csv("data/processed/credit_risk_clean.csv")   
    X = prepare(df)                                      
    y = df[TARGET]                                       

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y,
        test_size=0.40,          
        stratify=y,             
        random_state=42,        
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest,
        test_size=0.50,          
        stratify=y_rest,
        random_state=42,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test   
