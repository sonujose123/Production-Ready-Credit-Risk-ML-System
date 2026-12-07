import joblib                                      
import matplotlib
matplotlib.use("Agg")                              
import matplotlib.pyplot as plt                   
import pandas as pd                                
from sklearn.impute import SimpleImputer           
from sklearn.linear_model import LogisticRegression    
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve   
from sklearn.pipeline import make_pipeline         
from sklearn.preprocessing import StandardScaler   

from src.common import CATEGORY_OPTIONS, load_and_split    

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()   


text_columns = list(CATEGORY_OPTIONS)              
X_train_lr = pd.get_dummies(X_train, columns=text_columns, dtype=int)   
X_val_lr = pd.get_dummies(X_val, columns=text_columns, dtype=int)       


baseline = make_pipeline(
    SimpleImputer(strategy="median"),              
    StandardScaler(),                              
    LogisticRegression(max_iter=1000),             
)
baseline.fit(X_train_lr, y_train)                  
lr_prob = baseline.predict_proba(X_val_lr)[:, 1]   


bundle = joblib.load("models/credit_model.joblib") 
xgb_model = bundle["model"]                       
xgb_prob = xgb_model.predict_proba(X_val)[:, 1]   


rows = []                                         
for name, prob in [("Logistic Regression", lr_prob), ("XGBoost", xgb_prob)]:  
    rows.append({
        "model": name,
        "roc_auc": roc_auc_score(y_val, prob),                 
        "pr_auc": average_precision_score(y_val, prob),       
        "brier": brier_score_loss(y_val, prob),               
        "log_loss": log_loss(y_val, prob),                   
    })
results = pd.DataFrame(rows).set_index("model").round(4)      
print(results)
print("\nRandom-guessing PR-AUC would be:", round(y_val.mean(), 3))   


plt.figure(figsize=(6, 5))
for name, prob in [("Logistic Regression", lr_prob), ("XGBoost", xgb_prob)]:
    false_positive_rate, true_positive_rate, _ = roc_curve(y_val, prob)   
    plt.plot(false_positive_rate, true_positive_rate, label=name)         
plt.plot([0, 1], [0, 1], "k--", label="Random guessing")                  
plt.xlabel("False positive rate (good customers wrongly flagged)")
plt.ylabel("True positive rate (defaulters correctly caught)")
plt.title("Model comparison (validation set)")
plt.legend()
plt.tight_layout()
plt.savefig("reports/model_comparison.png", dpi=150)          
