import joblib                              # Loads the saved model
import matplotlib
matplotlib.use("Agg")                      # Draw charts to files without opening windows
import matplotlib.pyplot as plt            # Charts
import numpy as np                         # Number tools
import pandas as pd                        # Tables
import xgboost as xgb                      # We use XGBoost's built-in SHAP calculation

from src.common import load_and_split      # Our shared data loader

# ---------- 1. Load the saved model and some data ----------
bundle = joblib.load("models/credit_model.joblib")     # The file saved by train.py
model = bundle["model"]                                # Take the model out of the dictionary
X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
sample = X_test.sample(2000, random_state=42)          # 2,000 random test loans keep this fast

# ---------- 2. Ask XGBoost for SHAP values ----------
data = xgb.DMatrix(sample, enable_categorical=True)    # XGBoost's own data format
contributions = model.get_booster().predict(data, pred_contribs=True)
# pred_contribs=True returns SHAP values: one row per applicant, one column per feature,
# plus a final column holding the "base value" (the average score)

shap_values = pd.DataFrame(contributions[:, :-1], columns=sample.columns)   # All columns except the last, labelled with feature names
base_value = contributions[0, -1]                      # The last column is the base value (same for every applicant)

# ---------- 3. Check that the contributions add up ----------
raw_prob = model.predict_proba(sample)[:, 1]           # The model's raw probabilities
raw_score = np.log(raw_prob / (1 - raw_prob))          # Convert to log-odds, the scale SHAP works in
rebuilt_score = base_value + shap_values.sum(axis=1)   # base value + all contributions, per applicant
print("Contributions add up to the model score:", np.allclose(rebuilt_score, raw_score, atol=1e-3))   # Should print True

# ---------- 4. Which features matter most overall? ----------
importance = shap_values.abs().mean().sort_values(ascending=False)   # Average size of each feature's impact (ignoring direction)
print("\nAverage impact per feature:")
print(importance.round(3))

top = importance.head(10).sort_values()                # Top 10, smallest first so the biggest bar lands at the top of the chart
plt.figure(figsize=(7, 4.5))                           # A new canvas
plt.barh(top.index, top.values)                        # Horizontal bars: feature names vs impact
plt.xlabel("Average impact on default risk")
plt.title("What drives the model's predictions")
plt.tight_layout()                                     # Stops labels overlapping
plt.savefig("reports/shap_importance.png", dpi=150)    # Save the chart for your README

# ---------- 5. Why did the model score ONE applicant this way? ----------
applicant = sample.iloc[[0]]                           # First applicant; [[0]] keeps it as a one-row table
one = shap_values.iloc[0].sort_values(key=abs, ascending=False)   # Their contributions, biggest impact (up or down) first

print("\nApplicant:")
print(applicant.iloc[0].to_dict())                     # Their details as a dictionary
print("\nTop reasons (positive = raises risk, negative = lowers risk):")
for feature, impact in one.head(6).items():            # The six biggest reasons
    print(f"  {feature:28s} value={applicant.iloc[0][feature]!s:12s} impact={impact:+.2f}")   # :+.2f always shows a + or - sign

# ---------- 6. Draw that explanation as a bar chart ----------
top_reasons = one.head(6).sort_values()                # Six biggest reasons, ordered for plotting
colors = ["tab:red" if v > 0 else "tab:green" for v in top_reasons.values]   # Red raises risk, green lowers it
plt.figure(figsize=(7, 4))
plt.barh(top_reasons.index, top_reasons.values, color=colors)
plt.axvline(0, color="black", linewidth=0.8)           # A vertical line at zero
plt.xlabel("Impact on default risk (red = raises, green = lowers)")
plt.title("Why this applicant got this score")
plt.tight_layout()
plt.savefig("reports/shap_one_applicant.png", dpi=150)