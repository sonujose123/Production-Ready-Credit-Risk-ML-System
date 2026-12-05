import joblib                                      # Loads the saved XGBoost bundle
import matplotlib
matplotlib.use("Agg")                              # Draw charts to files without opening windows
import matplotlib.pyplot as plt                    # Charts
import pandas as pd                                # Tables
from sklearn.impute import SimpleImputer           # Fills in missing values
from sklearn.linear_model import LogisticRegression    # Our baseline model
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve   # Scoring tools
from sklearn.pipeline import make_pipeline         # Chains steps so they run one after another
from sklearn.preprocessing import StandardScaler   # Rescales numbers to a similar range

from src.common import CATEGORY_OPTIONS, load_and_split    # Shared settings and data loader

# ---------- 1. Load the data ----------
X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()   # The same split as train.py, so the comparison is fair

# ---------- 2. Prepare the data for Logistic Regression ----------
text_columns = list(CATEGORY_OPTIONS)              # The names of our four text columns
X_train_lr = pd.get_dummies(X_train, columns=text_columns, dtype=int)   # Turn each text choice into its own 0/1 column
X_val_lr = pd.get_dummies(X_val, columns=text_columns, dtype=int)       # Same for validation (the fixed category lists keep the columns identical)

# ---------- 3. Train the baseline: Logistic Regression ----------
baseline = make_pipeline(
    SimpleImputer(strategy="median"),              # Step 1: fill missing numbers with the column's median
    StandardScaler(),                              # Step 2: rescale each column so no column dominates because of its units
    LogisticRegression(max_iter=1000),             # Step 3: the model (max_iter=1000 gives it enough rounds to settle)
)
baseline.fit(X_train_lr, y_train)                  # Learn from the training data only
lr_prob = baseline.predict_proba(X_val_lr)[:, 1]   # Default probabilities for validation loans ([:, 1] = chance of default)

# ---------- 4. Load our XGBoost model (trained in train.py) ----------
bundle = joblib.load("models/credit_model.joblib") # The file saved by train.py
xgb_model = bundle["model"]                        # Take the model out of the dictionary
xgb_prob = xgb_model.predict_proba(X_val)[:, 1]    # Its raw default probabilities for validation loans

# ---------- 5. Compare both models on the validation set ----------
rows = []                                          # Will collect one result per model
for name, prob in [("Logistic Regression", lr_prob), ("XGBoost", xgb_prob)]:   # Loop over both models
    rows.append({
        "model": name,
        "roc_auc": roc_auc_score(y_val, prob),                 # Ranking quality (higher is better)
        "pr_auc": average_precision_score(y_val, prob),        # Quality at finding defaulters (higher is better)
        "brier": brier_score_loss(y_val, prob),                # Probability error (lower is better)
        "log_loss": log_loss(y_val, prob),                     # Punishes confident mistakes (lower is better)
    })
results = pd.DataFrame(rows).set_index("model").round(4)       # Make a table with one row per model
print(results)
print("\nRandom-guessing PR-AUC would be:", round(y_val.mean(), 3))   # The default rate: the score a coin flip would get

# ---------- 6. Draw the ROC curves ----------
plt.figure(figsize=(6, 5))
for name, prob in [("Logistic Regression", lr_prob), ("XGBoost", xgb_prob)]:
    false_positive_rate, true_positive_rate, _ = roc_curve(y_val, prob)   # Points along the curve (the third value is unused, hence "_")
    plt.plot(false_positive_rate, true_positive_rate, label=name)         # Draw one line per model
plt.plot([0, 1], [0, 1], "k--", label="Random guessing")                  # The diagonal: a model with no skill
plt.xlabel("False positive rate (good customers wrongly flagged)")
plt.ylabel("True positive rate (defaulters correctly caught)")
plt.title("Model comparison (validation set)")
plt.legend()
plt.tight_layout()
plt.savefig("reports/model_comparison.png", dpi=150)           # Saved for your README