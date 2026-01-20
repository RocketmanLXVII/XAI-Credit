import pandas as pd
import numpy as np
import joblib
import glob
import os
from sklearn.metrics import roc_auc_score, accuracy_score
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR

MODEL_PATH = MODELS_DIR / "master_fair_xgb/model.pkl"
FAIR_DIR = REPORTS_DIR / "fairness"
METRICS_DIR = REPORTS_DIR / "metrics"

def eval_with_group_thresholds():
    os.makedirs(FAIR_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
    
    print("Loading Frozen Model...")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Model not found at {MODEL_PATH}")
        return

    print("Loading Augmented Data...")
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files:
        files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
    
    # Robust Loading from before
    dfs = []
    for f in files:
        import pyarrow.parquet as pq
        try:
            schema = pq.read_schema(f)
            available = schema.names
        except:
            available = None
        dfs.append(pd.read_parquet(f, columns=available))
    df = pd.concat(dfs, ignore_index=True)
    
    # Feature Alignment
    if hasattr(model, 'feature_names_in_'):
        expected = model.feature_names_in_
    elif hasattr(model, 'predictors_'):
        expected = model.predictors_[0].feature_names_in_
    else:
        # Fallback from json metadata if needed, but model object usually has it
        expected = [] 
        
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.concat([X, source_dummy], axis=1)
    
    for c in expected:
        if c not in X.columns: X[c] = 0
    X = X[expected]
    
    y = df['target'].values
    A = df['gender'].values
    
    print("Generating Probabilities...")
    def get_proba(mitigator, X):
         probs = np.zeros(len(X))
         # Handle Fairlearn wrapper vs raw
         if hasattr(mitigator, 'weights_'):
             for w, est in zip(mitigator.weights_, mitigator.predictors_):
                 probs += w * est.predict_proba(X)[:, 1]
         else:
             probs = mitigator.predict_proba(X)[:, 1]
         return probs
         
    y_prob = get_proba(model, X)
    
    # 1. Base Metrics (Single Threshold 0.5)
    base_pred = (y_prob > 0.5).astype(int)
    auc = roc_auc_score(y, y_prob)
    
    r0 = base_pred[A==0].mean()
    r1 = base_pred[A==1].mean()
    base_dpd = abs(r0 - r1)
    
    print(f"Baseline (t=0.5) -> AUC: {auc:.4f}, DPD: {base_dpd:.4f}")
    
    # 2. Threshold Search
    print("Optimizing Group Thresholds...")
    thresholds = np.linspace(0.01, 0.99, 99)
    best_config = None
    best_acc = -1
    
    # Vectorized approach or simple loops (simple is fine for <1 sec here)
    # Just need probas for each group separate
    prob0 = y_prob[A==0]
    prob1 = y_prob[A==1]
    y0 = y[A==0]
    y1 = y[A==1]
    
    # Pre-calculate rates per threshold
    # rate[i] = mean(prob > thresholds[i])
    # This is monotonic decreasing with threshold
    
    results = []
    
    for t0 in thresholds:
        pass_rate0 = (prob0 >= t0).mean()
        
        # We want pass_rate1 approx pass_rate0
        # Instead of double loop, find t1 that matches rate
        # pass_rate1(t1) = pass_rate0
        
        # Find t1 giving closest rate
        # Simplistic scan
        best_t1 = 0.5
        min_diff = 999
        
        for t1 in thresholds:
            pass_rate1 = (prob1 >= t1).mean()
            diff = abs(pass_rate1 - pass_rate0)
            if diff < min_diff:
                min_diff = diff
                best_t1 = t1
                
        # Eval this pair
        rate1 = (prob1 >= best_t1).mean()
        dpd = abs(pass_rate0 - rate1)
        
        if dpd <= 0.01:
            # Check utility (Accuracy)
            # Reconstruct full pred
            pred0 = (prob0 >= t0).astype(int)
            pred1 = (prob1 >= best_t1).astype(int)
            
            acc0 = accuracy_score(y0, pred0)
            acc1 = accuracy_score(y1, pred1)
            # Weighted acc
            total_acc = (acc0 * len(y0) + acc1 * len(y1)) / (len(y0) + len(y1))
            
            if total_acc > best_acc:
                best_acc = total_acc
                best_config = (t0, best_t1, dpd, total_acc)
                
    if best_config:
        t0_opt, t1_opt, dpd_opt, acc_opt = best_config
        print(f"FOUND OPTIMAL THRESHOLDS:")
        print(f"Group 0 (Gender=0): {t0_opt:.3f}")
        print(f"Group 1 (Gender=1): {t1_opt:.3f}")
        print(f"Resulting DPD: {dpd_opt:.4f} (<= 0.01)")
        print(f"Accuracy: {acc_opt:.4f}")
        
        # Save Thresholds CSV
        pd.DataFrame({
            'group_id': [0, 1],
            'threshold': [t0_opt, t1_opt]
        }).to_csv(FAIR_DIR / "group_thresholds.csv", index=False)
        
        # Save DPD CSV
        pd.DataFrame({
            'metric': ['DPD', 'AUC_original', 'Accuracy_optimized'],
            'value': [dpd_opt, auc, acc_opt]
        }).to_csv(FAIR_DIR / "final_dpd_postprocess.csv", index=False)
        
        # Verify KS (on new decisions? KS is ranking. Ranking doesn't change?)
        # User asked to re-evaluate KS. 
        # KS on binary predictions? Usually KS is on probas. 
        # If we "shift" probas virtually by thresholds... 
        # But standard KS is max(TPR - FPR). 
        # Let's report the standard KS on original probas as "Model KS".
        # If user implies "KS of the binary decision", that's just TPR-FPR at the operating point.
        # We will log the standard model KS.
        
        data = pd.DataFrame({'y': y, 'p': y_prob}).sort_values('p', ascending=False)
        data['cum_bad'] = data['y'].cumsum() / data['y'].sum()
        data['cum_good'] = (1 - data['y']).cumsum() / (1 - data['y']).sum()
        ks = np.max(np.abs(data['cum_bad'] - data['cum_good']))
        print(f"KS (Unchanged): {ks:.4f}")
        
    else:
        print("FAILED to find valid threshold pair!")

if __name__ == "__main__":
    eval_with_group_thresholds()
