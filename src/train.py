import joblib                                            
import numpy as np                                       
import pandas as pd                                      
from sklearn.isotonic import IsotonicRegression          
from sklearn.metrics import brier_score_loss, roc_auc_score   
from xgboost import XGBClassifier                        

from src.common import LOSS_IF_DEFAULT, PROFIT_IF_REPAID, load_and_split   


X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()    
print("Rows:", len(X_train), "train,", len(X_val), "validation,", len(X_test), "test")


model = XGBClassifier(
    n_estimators=400,          
    learning_rate=0.05,        
    max_depth=4,               
    subsample=0.8,             
    colsample_bytree=0.8,      
    enable_categorical=True,   
    random_state=42,           
)
model.fit(X_train, y_train)    


raw_val = model.predict_proba(X_val)[:, 1]   
calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")   
calibrator.fit(raw_val, y_val)               


def calibrated_probability(X):               
    raw = model.predict_proba(X)[:, 1]        
    return np.clip(calibrator.predict(raw), 0.001, 0.999)   



def total_profit(prob, X, y, threshold):      
    amount = X["loan_amnt"].to_numpy()        
    defaulted = y.to_numpy() == 1             
    profit_per_loan = np.where(defaulted, -LOSS_IF_DEFAULT * amount, PROFIT_IF_REPAID * amount)
   
    approved = prob < threshold               
    return profit_per_loan[approved].sum()    


val_prob = calibrated_probability(X_val)      
best_threshold = 0.5                         
best_profit = -np.inf                         
for threshold in np.arange(0.01, 1.00, 0.01): 
    profit = total_profit(val_prob, X_val, y_val, threshold)
    if profit > best_profit:                  
        best_profit = profit                  
        best_threshold = round(float(threshold), 2)   
        
raw_test = model.predict_proba(X_test)[:, 1]  
test_prob = calibrated_probability(X_test)   

print("\nTest ROC-AUC           :", round(roc_auc_score(y_test, test_prob), 4))          
print("Test Brier (raw)       :", round(brier_score_loss(y_test, raw_test), 4))          
print("Test Brier (calibrated):", round(brier_score_loss(y_test, test_prob), 4))         

table = pd.DataFrame({"predicted": test_prob, "actual": y_test.to_numpy()})   
table["risk_group"] = pd.cut(table["predicted"], bins=[0, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0])   
print("\nPredicted vs actual default rate on the test set:")
print(table.groupby("risk_group", observed=True).agg(
    loans=("actual", "size"),                 
    predicted=("predicted", "mean"),         
    actual=("actual", "mean"),              
).round(3))

print("\nBusiness result on the test set:")
for label, t in [("Approve everyone", 1.01), ("Threshold 0.50", 0.50), (f"Our threshold {best_threshold}", best_threshold)]:
    approved_share = (test_prob < t).mean()                       
    profit = total_profit(test_prob, X_test, y_test, t)           
    print(f"  {label:20s} approved={approved_share:6.1%}  profit=${profit:,.0f}")


bundle = {"model": model, "calibrator": calibrator, "threshold": best_threshold}   
joblib.dump(bundle, "models/credit_model.joblib")                 
print("\nSaved models/credit_model.joblib")
