import pandas as pd
import numpy as np
import xgboost as xgb
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from src.utils.config import DATA_DIR, REPORTS_DIR, RANDOM_STATE

HARMONIZED_DIR = DATA_DIR / "harmonized"
DIAG_DIR = REPORTS_DIR / "master_diagnostic"

def load_all_datasets():
    print("Loading Harmonized Datasets...")
    files = glob.glob(str(HARMONIZED_DIR / "*.parquet"))
    datasets = {}
    for f in files:
        name = os.path.basename(f).replace(".parquet", "").capitalize()
        datasets[name] = pd.read_parquet(f)
    print(f"Loaded {len(datasets)} datasets: {list(datasets.keys())}")
    return datasets

def get_proxies(name, df):
    # Heuristic for sensitive
    sensitive_cols = ['age', 'gender', 'sex', 'race'] 
    
    # Identify actual columns present
    sens_present = [c for c in df.columns if any(s in c.lower() for s in sensitive_cols)]
    
    candidates = [c for c in df.columns if c not in sens_present and c != 'target' and c != 'source_id']
    
    proxy_scores = []
    
    for feat in candidates:
        if pd.api.types.is_numeric_dtype(df[feat]):
            for s in sens_present:
                if pd.api.types.is_numeric_dtype(df[s]):
                    corr = abs(df[feat].corr(df[s]))
                    if corr > 0.3:
                        proxy_scores.append({
                            'Dataset': name,
                            'Feature': feat,
                            'Sensitive': s,
                            'Correlation': corr
                        })
    return proxy_scores

def estimate_ceiling_and_noise(name, df):
    results = []
    
    X = df.drop(columns=['target', 'source_id'])
    y = df['target']
    
    # 1. Unconstrained Baseline (Ceiling)
    print(f"[{name}] Estimating Ceiling...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05, random_state=RANDOM_STATE, n_jobs=1)
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    
    results.append({'Dataset': name, 'Type': 'Ceiling', 'Noise_Level': 0.0, 'AUC': auc})
    
    # 2. Noise Injection (1%, 5%)
    for noise in [0.01, 0.05]:
        print(f"[{name}] Noise Test ({noise*100}%)...")
        y_train_noisy = y_train.copy()
        n_flip = int(noise * len(y_train))
        flip_idx = np.random.choice(y_train.index, n_flip, replace=False)
        y_train_noisy.loc[flip_idx] = 1 - y_train_noisy.loc[flip_idx]
        
        model.fit(X_train, y_train_noisy)
        auc_n = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) # Validated on REAL labels
        results.append({'Dataset': name, 'Type': 'Noise_Robustness', 'Noise_Level': noise, 'AUC': auc_n})
        
    return results

def run_cross_domain(datasets):
    matrix = []
    
    # Unified Schema Assumed (since harmonized)
    # Check features match
    common_cols = None
    for df in datasets.values():
        cols = set(df.drop(columns=['target', 'source_id']).columns)
        if common_cols is None: common_cols = cols
        else: common_cols = common_cols.intersection(cols)
    
    common_cols = list(common_cols)
    
    for test_name, df_test in datasets.items():
        print(f"Cross-Domain: Testing on {test_name}...")
        
        # Test Set
        X_test = df_test[common_cols]
        y_test = df_test['target']
        
        # Train Set (All except Test Domain)
        train_dfs = [df for name, df in datasets.items() if name != test_name]
        df_train = pd.concat(train_dfs)
        X_train = df_train[common_cols]
        y_train = df_train['target']
        
        model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05, random_state=RANDOM_STATE, n_jobs=1)
        model.fit(X_train, y_train)
        
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        
        matrix.append({'Train_Set': 'Rest', 'Test_Set': test_name, 'AUC': auc})
        print(f"  -> AUC (Rest -> {test_name}): {auc:.4f}")
        
    return matrix

def run_diagnostics():
    os.makedirs(DIAG_DIR, exist_ok=True)
    datasets = load_all_datasets()
    
    all_proxies = []
    all_ceilings = []
    
    # Per-Dataset Tests
    for name, df in datasets.items():
        # Proxies
        all_proxies.extend(get_proxies(name, df))
        # Ceiling
        all_ceilings.extend(estimate_ceiling_and_noise(name, df))
        
    # Cross-Domain Tests
    cross_results = run_cross_domain(datasets)
    
    # Save Results
    pd.DataFrame(all_proxies).to_csv(DIAG_DIR / "proxy_audit.csv", index=False)
    
    ceilings_df = pd.DataFrame(all_ceilings)
    ceilings_df.to_csv(DIAG_DIR / "ceiling_noise.csv", index=False)
    
    cross_df = pd.DataFrame(cross_results)
    cross_df.to_csv(DIAG_DIR / "cross_domain.csv", index=False)
    
    # Summary
    print("\n=== Master Diagnostic Summary ===")
    print("Ceiling & Noise:")
    print(ceilings_df)
    print("\nCross-Domain Generalization:")
    print(cross_df)
    
    print(f"\nSaved all artifacts to {DIAG_DIR}")

if __name__ == "__main__":
    run_diagnostics()
