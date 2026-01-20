import pandas as pd
import numpy as np
import xgboost as xgb
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from src.data.mock_loader import load_multi_datasets
from src.utils.config import REPORTS_DIR, RANDOM_STATE, TARGET_COLUMN

DIAG_DIR = REPORTS_DIR / "diagnostic"

def audit_features(name, df):
    """
    Analyzes features for missingness and correlation with sensitive attributes.
    """
    print(f"[{name}] Auditing Features...")
    
    stats = []
    
    # Identify Sensitive Cols (heuristic for now)
    sensitive_cols = [c for c in df.columns if c in ['sex', 'age_group', 'marriage', 'race']]
    if not sensitive_cols:
        # Fallback if specific names not found
        sensitive_cols = ['sex'] if 'sex' in df.columns else []
        
    features = [c for c in df.columns if c != TARGET_COLUMN and c not in sensitive_cols]
    
    for feat in features:
        # Missing
        missing_pct = df[feat].isnull().mean()
        
        # Proxy Check: Max Correlation with any Sensitive Attribute
        max_corr = 0
        for s in sensitive_cols:
            if s in df.columns:
                # Point-Biserial / Pearson
                try:
                    c = abs(df[feat].corr(df[s]))
                    if c > max_corr: max_corr = c
                except:
                    pass
        
        stats.append({
            'Dataset': name,
            'Feature': feat,
            'Missing_Pct': missing_pct,
            'Max_Sensitive_Corr': max_corr
        })
        
    return pd.DataFrame(stats)

def estimate_ceiling(name, df):
    """
    Trains a high-capacity unconstrained model to estimate performance ceiling.
    """
    print(f"[{name}] Estimating AUC Ceiling...")
    
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    
    # High Capacity Model (Bagging wrapper or simply deep trees)
    # Using specific strong parameters
    model = xgb.XGBClassifier(
        n_estimators=200, 
        max_depth=6, 
        learning_rate=0.05, 
        subsample=0.8, 
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=1
    )
    
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    
    return auc

def run_diagnostics():
    os.makedirs(DIAG_DIR, exist_ok=True)
    datasets = load_multi_datasets()
    
    all_audits = []
    ceilings = []
    
    for name, df in datasets.items():
        # 1. Feature Audit
        audit_df = audit_features(name, df)
        all_audits.append(audit_df)
        
        # 2. Ceiling Est
        auc = estimate_ceiling(name, df)
        ceilings.append({'Dataset': name, 'Estimated_Ceiling_AUC': auc})
        print(f"[{name}] Ceiling AUC: {auc:.4f}")
        
    # Save Outputs
    full_audit = pd.concat(all_audits)
    full_audit.to_csv(DIAG_DIR / "feature_audit.csv", index=False)
    
    ceiling_df = pd.DataFrame(ceilings)
    ceiling_df.to_csv(DIAG_DIR / "ceiling_estimates.csv", index=False)
    
    print("\n=== Diagnostic Summary ===")
    print(ceiling_df)
    
    # Identify Proxies
    proxies = full_audit[full_audit['Max_Sensitive_Corr'] > 0.3].sort_values('Max_Sensitive_Corr', ascending=False)
    print("\n=== Top Potential Proxies (Corr > 0.3) ===")
    print(proxies[['Dataset', 'Feature', 'Max_Sensitive_Corr']].head(10))
    proxies.to_csv(DIAG_DIR / "identified_proxies.csv", index=False)
    
    print(f"Diagnostic reports saved to {DIAG_DIR}")

if __name__ == "__main__":
    run_diagnostics()
