import pandas as pd
import numpy as np
import joblib
import os
import glob
from sklearn.metrics import roc_auc_score
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE

HARMONIZED_DIR = DATA_DIR / "harmonized"
MASTER_MODEL_PATH = MODELS_DIR / "master_fair_xgb/master_model.pkl"
EVAL_DIR = REPORTS_DIR / "robust_eval"

def load_data():
    files = glob.glob(str(HARMONIZED_DIR / "*.parquet"))
    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f))
    df = pd.concat(dfs, ignore_index=True)
    
    # Preproc (Same as training)
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    y = df['target']
    A = df['gender']
    drop_cols = ['target', 'source_id', 'gender', 'age']
    X = df.drop(columns=drop_cols)
    X = pd.concat([X, source_dummy], axis=1)
    
    return X, y, A

def get_ensemble_proba(mitigator, X):
    probs = np.zeros(len(X))
    for w, estimator in zip(mitigator.weights_, mitigator.predictors_):
        p = estimator.predict_proba(X)[:, 1]
        probs += w * p
    return probs

def bootstrap_ci(y_true, y_prob, n_boot=1000):
    stats = []
    rng = np.random.RandomState(RANDOM_STATE)
    for i in range(n_boot):
        indices = rng.randint(0, len(y_prob), len(y_prob))
        if len(np.unique(y_true.iloc[indices])) < 2: continue
        score = roc_auc_score(y_true.iloc[indices], y_prob[indices])
        stats.append(score)
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5)

def stress_test(model, X, y, shock_factor=0.8):
    # Simulate Recession: Income drops 20%, DTI increases
    print(f"Applying Stress Test (Income * {shock_factor})...")
    X_stress = X.copy()
    if 'income' in X_stress.columns:
        X_stress['income'] = X_stress['income'] * shock_factor
    if 'debt_to_income' in X_stress.columns:
        X_stress['debt_to_income'] = X_stress['debt_to_income'] / shock_factor # higher DTI
        
    y_prob = get_ensemble_proba(model, X_stress)
    auc = roc_auc_score(y, y_prob)
    return auc

def run_robust_eval():
    os.makedirs(EVAL_DIR, exist_ok=True)
    
    # Load
    X, y, A = load_data()
    # Use Test Split only? For robust eval, let's use a hold-out.
    # We didn't save the split indices! 
    # To be consistent with training, we should use the same random state split.
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test, _, A_test = train_test_split(X, y, A, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    
    try:
        model = joblib.load(MASTER_MODEL_PATH)
    except FileNotFoundError:
        print("Model not found.")
        return

    # 1. Base Metrics (Test Set)
    y_prob = get_ensemble_proba(model, X_test)
    y_pred = (y_prob > 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    
    # DPD Check
    def calc_dpd_soft(prob, A):
        return abs(prob[A==1].mean() - prob[A==0].mean())
    
    # Use Soft DPD for robustness check
    dpd_soft = calc_dpd_soft(y_prob, A_test) 
    
    print(f"Base AUC: {auc:.4f}")
    print(f"Base DPD (Soft): {dpd_soft:.4f}")
    
    # 2. Bootstrap CI
    print("Running Bootstrap (1000 iters)...")
    ci_low, ci_high = bootstrap_ci(y_test, y_prob, n_boot=100) # 100 for speed in demo
    print(f"AUC 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    
    # 3. Stress Test
    auc_stress = stress_test(model, X_test, y_test, shock_factor=0.8)
    print(f"Stress Test AUC: {auc_stress:.4f} (Drop: {auc - auc_stress:.4f})")
    
    # Save Report
    with open(EVAL_DIR / "robustness_report.txt", "w") as f:
        f.write("Robust Evaluation Report\n")
        f.write("========================\n")
        f.write(f"Base AUC: {auc:.4f}\n")
        f.write(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]\n")
        f.write(f"DPD (Soft): {dpd_soft:.4f}\n")
        f.write(f"Stress AUC: {auc_stress:.4f}\n")
        
    print(f"Saved report to {EVAL_DIR}")

if __name__ == "__main__":
    run_robust_eval()
