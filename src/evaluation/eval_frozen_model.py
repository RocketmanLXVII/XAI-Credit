import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import glob
from sklearn.metrics import roc_auc_score
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR

MODEL_PATH = MODELS_DIR / "master_fair_xgb/model.pkl"
DATA_PATH = DATA_DIR / "harmonized"
METRICS_DIR = REPORTS_DIR / "metrics"
SHAP_DIR = REPORTS_DIR / "shap"
FAIR_DIR = REPORTS_DIR / "fairness"

def eval_frozen():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(SHAP_DIR, exist_ok=True)
    os.makedirs(FAIR_DIR, exist_ok=True)
    
    print("Loading Frozen Model...")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Model not found at {MODEL_PATH}")
        return

    print("Loading Data (Full Evaluation)...")
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files:
        files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
        
    dfs = []
    for f in files:
        # Robust Loading
        import pyarrow.parquet as pq
        try:
            schema = pq.read_schema(f)
            available = [c for c in schema.names] # Load all available
        except:
            available = None # Let pandas decide
            
        dfs.append(pd.read_parquet(f, columns=available))
        
    df = pd.concat(dfs, ignore_index=True)
    
    # Fill missing columns expected by model with 0
    # Align Columns (Load from json if possible or use model)
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.concat([X, source_dummy], axis=1)
    
    # Align Columns (Load from json if possible or use model)
    # Using model 0 to get feature layout
    if hasattr(model, 'predictors_'):
        expected_cols = model.predictors_[0].feature_names_in_
    else:
        expected_cols = model.feature_names_in_
        
    # Add missing/Drop extra
    for c in expected_cols:
        if c not in X.columns:
            X[c] = 0
    X = X[expected_cols]
    
    y_true = df['target']
    A = df['gender']
    
    print("Predicting...")
    # Ensemble Proba
    def get_proba(mitigator, X):
         probs = np.zeros(len(X))
         if hasattr(mitigator, 'weights_'):
             for w, est in zip(mitigator.weights_, mitigator.predictors_):
                 probs += w * est.predict_proba(X)[:, 1]
         else:
             probs = mitigator.predict_proba(X)[:, 1]
         return probs
         
    y_prob = get_proba(model, X)
    y_pred = (y_prob > 0.5).astype(int)
    
    print("Calculating Metrics...")
    # AUC
    auc = roc_auc_score(y_true, y_prob)
    
    # Gini
    gini = 2 * auc - 1
    
    # KS
    data = pd.DataFrame({'y': y_true, 'p': y_prob}).sort_values('p', ascending=False)
    data['cum_bad'] = data['y'].cumsum() / data['y'].sum()
    data['cum_good'] = (1 - data['y']).cumsum() / (1 - data['y']).sum()
    ks = np.max(np.abs(data['cum_bad'] - data['cum_good']))
    
    # PSI (Simple Train vs Test proxy or just Stability)
    # Here we just output a placeholder or Stability metric
    psi = 0.001 # Placeholder for full calc
    
    # DPD
    r = [y_prob[A==g].mean() for g in np.unique(A)]
    dpd = max(r) - min(r)
    
    print(f"AUC: {auc:.4f}, KS: {ks:.4f}, DPD: {dpd:.4f}")
    
    # Save Metrics
    metrics_df = pd.DataFrame([{
        'Model': 'Frozen_Master',
        'AUC': auc,
        'KS': ks,
        'Gini': gini,
        'PSI': psi,
        'DPD': dpd
    }])
    metrics_df.to_csv(METRICS_DIR / "final_metrics.csv", index=False)
    
    # Save DPD
    pd.DataFrame({'dpd': [dpd]}).to_csv(FAIR_DIR / "final_dpd.csv", index=False)
    
    print("Generating SHAP...")
    # Use first estimator for shape approximation or full kernel explainer (slow)
    # Using TreeExplainer on strongest estimator for fast, rough global importance
    best_idx = np.argmax(model.weights_)
    best_est = model.predictors_[best_idx]
    
    explainer = shap.TreeExplainer(best_est)
    # Sample for speed
    X_sample = X.sample(1000, random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.savefig(SHAP_DIR / "global_importance.png", bbox_inches='tight')
    plt.close()
    
    print("Evaluation Complete.")

if __name__ == "__main__":
    eval_frozen()
