import joblib                                            # Saves Python objects to a file
import numpy as np                                       # Number tools
import pandas as pd                                      # Tables
from sklearn.isotonic import IsotonicRegression          # The calibration tool
from sklearn.metrics import brier_score_loss, roc_auc_score   # Scoring functions
from xgboost import XGBClassifier                        # Our model

from src.common import LOSS_IF_DEFAULT, PROFIT_IF_REPAID, load_and_split   # Shared settings and helpers

# ---------- 1. Load and split the data ----------
X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()    # Six pieces, as in the old Step 3
print("Rows:", len(X_train), "train,", len(X_val), "validation,", len(X_test), "test")

# ---------- 2. Train the model ----------
model = XGBClassifier(
    n_estimators=400,          # Build 400 small trees, each fixing the previous trees' mistakes
    learning_rate=0.05,        # How much each tree may change the answer (small = careful)
    max_depth=4,               # Each tree asks at most 4 levels of questions
    subsample=0.8,             # Each tree sees a random 80% of the rows
    colsample_bytree=0.8,      # Each tree sees a random 80% of the columns
    enable_categorical=True,   # Let XGBoost use our text columns directly
    random_state=42,           # Repeatable results
)
model.fit(X_train, y_train)    # Learn from the training data only

# ---------- 3. Calibrate the probabilities (using the validation set) ----------
raw_val = model.predict_proba(X_val)[:, 1]    # The model's raw default probabilities for validation loans ([:, 1] = chance of default)
calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")   # A staircase curve that only goes up, kept within 0 to 1
calibrator.fit(raw_val, y_val)                # Learn the corrections: "when the model says X, the real default rate is Y"


def calibrated_probability(X):                # A small helper: raw probability -> corrected probability
    raw = model.predict_proba(X)[:, 1]        # Raw probability from the model
    return np.clip(calibrator.predict(raw), 0.001, 0.999)   # Apply the correction; clip avoids showing exactly 0% or 100%


# ---------- 4. Choose the approval threshold (using the validation set) ----------
def total_profit(prob, X, y, threshold):      # Money made if we approve every loan with risk below the threshold
    amount = X["loan_amnt"].to_numpy()        # Each loan's amount
    defaulted = y.to_numpy() == 1             # True where the borrower really defaulted
    profit_per_loan = np.where(defaulted, -LOSS_IF_DEFAULT * amount, PROFIT_IF_REPAID * amount)
    # For defaulted loans we lose 60% of the amount; for repaid loans we earn 10%
    approved = prob < threshold               # True for loans we would approve
    return profit_per_loan[approved].sum()    # Add up the profit of approved loans only


val_prob = calibrated_probability(X_val)      # Corrected probabilities for validation loans
best_threshold = 0.5                          # Starting guess
best_profit = -np.inf                         # "Minus infinity", so the first real profit always beats it
for threshold in np.arange(0.01, 1.00, 0.01): # Try 0.01, 0.02, ... 0.99
    profit = total_profit(val_prob, X_val, y_val, threshold)
    if profit > best_profit:                  # Is this the best so far?
        best_profit = profit                  # Remember its profit...
        best_threshold = round(float(threshold), 2)   # ...and the threshold itself (round avoids 0.1600000001)
print("\nBest threshold:", best_threshold)

# ---------- 5. Final report on the TEST set (never used for any decision above) ----------
raw_test = model.predict_proba(X_test)[:, 1]  # Raw probabilities for test loans
test_prob = calibrated_probability(X_test)    # Corrected probabilities for test loans

print("\nTest ROC-AUC           :", round(roc_auc_score(y_test, test_prob), 4))          # Ranking quality
print("Test Brier (raw)       :", round(brier_score_loss(y_test, raw_test), 4))          # Probability error before calibration (lower is better)
print("Test Brier (calibrated):", round(brier_score_loss(y_test, test_prob), 4))         # Probability error after calibration

table = pd.DataFrame({"predicted": test_prob, "actual": y_test.to_numpy()})   # One row per test loan
table["risk_group"] = pd.cut(table["predicted"], bins=[0, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0])   # Sort loans into risk buckets
print("\nPredicted vs actual default rate on the test set:")
print(table.groupby("risk_group", observed=True).agg(
    loans=("actual", "size"),                 # How many loans in the bucket
    predicted=("predicted", "mean"),          # Average predicted default probability
    actual=("actual", "mean"),                # Share that really defaulted
).round(3))

print("\nBusiness result on the test set:")
for label, t in [("Approve everyone", 1.01), ("Threshold 0.50", 0.50), (f"Our threshold {best_threshold}", best_threshold)]:
    approved_share = (test_prob < t).mean()                       # Share of loans approved
    profit = total_profit(test_prob, X_test, y_test, t)           # Profit with this rule
    print(f"  {label:20s} approved={approved_share:6.1%}  profit=${profit:,.0f}")

# ---------- 6. Save everything the API will need in ONE file ----------
bundle = {"model": model, "calibrator": calibrator, "threshold": best_threshold}   # A dictionary holding all three pieces
joblib.dump(bundle, "models/credit_model.joblib")                 # Write it to disk
print("\nSaved models/credit_model.joblib")