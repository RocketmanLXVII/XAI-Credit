import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import joblib
import os
import json
from src.utils.config import PROCESSED_DATA_DIR, MODELS_DIR, TARGET_COLUMN, RANDOM_STATE

def train_advanced_model():
    print("Loading processed data...")
    data_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found. Please run data loader.")
        
    df = pd.read_csv(data_path)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Feature names for constraint mapping
    feature_names = X.columns.tolist()
    
    # Define Monotonic Constraints
    # 1: Increasing (Higher value -> Higher probability of default)
    # -1: Decreasing (Higher value -> Lower probability of default)
    # 0: No constraint
    
    # Domain Knowledge:
    # PAY_0 to PAY_6: Higher repayment status (months delayed) -> Higher Risk (1)
    # BILL_AMT1...: Ambiguous, usually higher debt -> Higher Risk (1)
    # PAY_AMT1...: Higher payment -> Lower Risk (-1)
    
    constraints = {}
    for col in feature_names:
        if 'pay_' in col and 'amt' not in col: # Repayment status
            constraints[col] = 1 
        elif 'pay_amt' in col: # Payment amount
            constraints[col] = -1
        elif 'bill_amt' in col: # Bill amount
            constraints[col] = 0 # Can be complex, leave unconstrained or test
        else:
            constraints[col] = 0
            
    # Convert constraints to tuple in order of features
    mon_constraints_tuple = tuple(constraints[f] for f in feature_names)
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print("Training XGBoost with Monotonic Constraints...")
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'monotone_constraints': mon_constraints_tuple,
        'learning_rate': 0.1,
        'max_depth': 5,
        'n_estimators': 200,
        'seed': RANDOM_STATE
    }
    
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    train_preds = model.predict_proba(X_train)[:, 1]
    test_preds = model.predict_proba(X_test)[:, 1]
    
    train_auc = roc_auc_score(y_train, train_preds)
    test_auc = roc_auc_score(y_test, test_preds)
    
    print(f"XGBoost Train AUC: {train_auc:.4f}, Test AUC: {test_auc:.4f}")
    
    # Save
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save_model(MODELS_DIR / "xgboost_monotonic.json")
    print(f"Model saved to {MODELS_DIR / 'xgboost_monotonic.json'}")
    
    return model, test_auc

if __name__ == "__main__":
    train_advanced_model()
