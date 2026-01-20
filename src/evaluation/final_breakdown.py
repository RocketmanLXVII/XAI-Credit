import pandas as pd
import numpy as np
import joblib
import glob
import os
from sklearn.metrics import roc_auc_score
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR

MODEL_PATH = MODELS_DIR / "master_fair_xgb/baseline_model.pkl"
DATA_PATH = DATA_DIR / "harmonized"
METRICS_PATH = REPORTS_DIR / "metrics"

def eval_model():
    os.makedirs(METRICS_PATH, exist_ok=True)
    
    print("Loading Final Model...")
    try:
        model = joblib.load(MODEL_PATH)
    except:
        print("Model not found!")
        return

    # Helper for wrapped model
    def get_proba(mitigator, X):
         probs = np.zeros(len(X))
         # Unwrap if needed
         if hasattr(mitigator, 'weights_'):
             for w, est in zip(mitigator.weights_, mitigator.predictors_):
                 probs += w * est.predict_proba(X)[:, 1]
         else:
             probs = mitigator.predict_proba(X)[:, 1]
         return probs

    # Get feature names
    if hasattr(model, 'predictors_'):
        expected_cols = model.predictors_[0].feature_names_in_
    else:
        expected_cols = model.feature_names_in_

    files = glob.glob(str(DATA_PATH / "*.parquet"))
    results = []
    
    # Combined lists
    all_y_true = []
    all_y_prob = []
    all_A = []
    
    for f in files:
        name = os.path.basename(f).replace(".parquet", "")
        print(f"Evaluating on {name}...")
        
        df = pd.read_parquet(f)
        
        # Preproc
        # Add domain dummy (assuming model uses them)
        # But wait, if model was trained on combined, it expects domain_FICO etc.
        # Single dataset files DON'T have domain columns for other domains.
        # We must construct them manually for evaluation context.
        
        # Actually easier: Add source_id column if missing (it is in harmonized), then get_dummies
        # And align features.
        
        source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
        drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        X = pd.concat([X, source_dummy], axis=1)
        
        # Align
        for c in expected_cols:
            if c not in X.columns:
                X[c] = 0
        X = X[expected_cols]
        
        y = df['target']
        A = df['gender']
        
        y_prob = get_proba(model, X)
        y_pred = (y_prob > 0.5).astype(int) # Using 0.5 for standard eval
        
        auc = roc_auc_score(y, y_prob)
        
        # KS
        data = pd.DataFrame({'y': y, 'p': y_prob}).sort_values('p', ascending=False)
        data['cum_bad'] = data['y'].cumsum() / data['y'].sum()
        data['cum_good'] = (1 - data['y']).cumsum() / (1 - data['y']).sum()
        ks = np.max(np.abs(data['cum_bad'] - data['cum_good']))
        
        # DPD
        r = [y_prob[A==g].mean() for g in np.unique(A)]
        dpd = max(r) - min(r) if len(r) > 0 else 0
        
        results.append({
            'Dataset': name,
            'AUC': auc,
            'KS': ks,
            'DPD': dpd
        })
        
        all_y_true.extend(y)
        all_y_prob.extend(y_prob)
        all_A.extend(A)
        
    # Aggregate
    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)
    all_A = np.array(all_A)
    
    auc_agg = roc_auc_score(all_y_true, all_y_prob)
    r_agg = [all_y_prob[all_A==g].mean() for g in np.unique(all_A)]
    dpd_agg = max(r_agg) - min(r_agg)
    
    results.append({
        'Dataset': 'AGGREGATE',
        'AUC': auc_agg,
        'KS': 0, # Skip for agg
        'DPD': dpd_agg
    })
    
    pd.DataFrame(results).to_csv(METRICS_PATH / "final_breakdown.csv", index=False)
    print("Final Breakdown Saved.")

if __name__ == "__main__":
    eval_model()
