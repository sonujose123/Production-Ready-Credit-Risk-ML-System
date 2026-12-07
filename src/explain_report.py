import joblib                              
import matplotlib
matplotlib.use("Agg")                      
import matplotlib.pyplot as plt           
import numpy as np                         
import pandas as pd                      
import xgboost as xgb                      

from src.common import load_and_split      


bundle = joblib.load("models/credit_model.joblib")    
model = bundle["model"]                               
X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
sample = X_test.sample(2000, random_state=42)          


data = xgb.DMatrix(sample, enable_categorical=True)   
contributions = model.get_booster().predict(data, pred_contribs=True)


shap_values = pd.DataFrame(contributions[:, :-1], columns=sample.columns)   
base_value = contributions[0, -1]                      


raw_prob = model.predict_proba(sample)[:, 1]           
raw_score = np.log(raw_prob / (1 - raw_prob))          
rebuilt_score = base_value + shap_values.sum(axis=1)  
print("Contributions add up to the model score:", np.allclose(rebuilt_score, raw_score, atol=1e-3))   


importance = shap_values.abs().mean().sort_values(ascending=False)   
print("\nAverage impact per feature:")
print(importance.round(3))

top = importance.head(10).sort_values()                
plt.figure(figsize=(7, 4.5))                          
plt.barh(top.index, top.values)                        
plt.xlabel("Average impact on default risk")
plt.title("What drives the model's predictions")
plt.tight_layout()                                     
plt.savefig("reports/shap_importance.png", dpi=150)    

applicant = sample.iloc[[0]]                           
one = shap_values.iloc[0].sort_values(key=abs, ascending=False)   

print("\nApplicant:")
print(applicant.iloc[0].to_dict())                     
print("\nTop reasons (positive = raises risk, negative = lowers risk):")
for feature, impact in one.head(6).items():            
    print(f"  {feature:28s} value={applicant.iloc[0][feature]!s:12s} impact={impact:+.2f}")   

top_reasons = one.head(6).sort_values()                
colors = ["tab:red" if v > 0 else "tab:green" for v in top_reasons.values]   
plt.figure(figsize=(7, 4))
plt.barh(top_reasons.index, top_reasons.values, color=colors)
plt.axvline(0, color="black", linewidth=0.8)           
plt.xlabel("Impact on default risk (red = raises, green = lowers)")
plt.title("Why this applicant got this score")
plt.tight_layout()
plt.savefig("reports/shap_one_applicant.png", dpi=150)
