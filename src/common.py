import pandas as pd                                     # pandas: tables
from sklearn.model_selection import train_test_split    # Splits data randomly into two parts

TARGET = "loan_status"          # The column we want to predict (1 = default, 0 = repaid)

NUMBER_COLUMNS = [              # Columns that hold numbers
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORY_OPTIONS = {            # A dictionary: column name -> every allowed choice
    "person_home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent": ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
    "cb_person_default_on_file": ["N", "Y"],
}

FEATURES = NUMBER_COLUMNS + list(CATEGORY_OPTIONS)   # All input columns in one list; list(dictionary) gives its keys

LOSS_IF_DEFAULT = 0.60          # Business assumption: a defaulted loan loses 60% of its amount
PROFIT_IF_REPAID = 0.10         # Business assumption: a repaid loan earns 10% of its amount


def prepare(df):                                         # df = a table of applicants
    X = df[FEATURES].copy()                              # Keep only the input columns (drops loan_status); copy() protects the original
    for column, options in CATEGORY_OPTIONS.items():     # Go through each text column and its list of choices
        X[column] = pd.Categorical(X[column], categories=options)   # Mark the column as a category with a fixed set of choices
    return X                                             # Hand the prepared table back


def load_and_split():
    df = pd.read_csv("data/processed/credit_risk_clean.csv")   # Load the cleaned data from Step 2
    X = prepare(df)                                      # The inputs
    y = df[TARGET]                                       # The answers (0/1)

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y,
        test_size=0.40,          # 40% goes into a temporary pile, 60% is training data
        stratify=y,              # Keep the default rate the same in each part
        random_state=42,         # Same shuffle every time
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest,
        test_size=0.50,          # Split the pile in half: 20% validation, 20% test
        stratify=y_rest,
        random_state=42,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test   # Hand back all six pieces