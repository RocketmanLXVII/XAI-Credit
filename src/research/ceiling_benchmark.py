import pandas as pd
import numpy as np
import xgboost as xgb
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from src.utils.config import DATA_DIR, REPORTS_DIR, RANDOM_STATE

AG_DATA_DIR = DATA_DIR / "synthetic"
METRICS_DIR = REPORTS_DIR / "metrics"

def calculate_ks_gini(y_true, y_prob):
    # Sort
    data = pd.DataFrame({'y': y_true, 'p': y_prob}).sort_values('p', ascending=False)
    data['cum_bad'] = data['y'].cumsum() / data['y'].sum()
    data['cum_good'] = (1 - data['y']).cumsum() / (1 - data['y']).sum()
    ks = np.max(np.abs(data['cum_bad'] - data['cum_good']))
    
    auc = roc_auc_score(y_true, y_prob)
    gini = 2 * auc - 1
    return ks, gini

def benchmark_ceiling():
    os.makedirs(METRICS_DIR, exist_ok=True)
    
    # Load Augmented Data if available, else Harmonized
    # Check if synthetic exists
    files = glob.glob(str(AG_DATA_DIR / "*_augmented.parquet"))
    if not files:
        print("Augmented data not found, falling back to harmonized.")
        files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
        
    results = []
    
    for f in files:
        name = os.path.basename(f).replace("_augmented.parquet", "").replace(".parquet", "")
        print(f"Benchmarking Ceiling for {name}...")
        
        df = pd.read_parquet(f)
        
        # Drop non-features
        drop_cols = ['target', 'source_id', 'is_synthetic']
        # Also drop sensitive for "Fairness through Unawareness" baseline check? 
        # No, Ceiling should use ALL features to find max info.
        
        # But wait, user says "No protected attributes... used for prediction unless provably safe".
        # For CEILING, we usually want to know the absolute max including protected to see the "Fairness Cost".
        # Let's keep them for Ceiling, drop them for Fair Model.
        
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        y = df['target']
        
        # Encodings
        if 'gender' in X.columns and X['gender'].dtype == 'object':
             X['gender'] = X['gender'].astype('category').cat.codes
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
        
        # High Capacity Model
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        auc = roc_auc_score(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ks, gini = calculate_ks_gini(y_test, y_prob)
        
        print(f"  -> AUC: {auc:.4f} | KS: {ks:.4f}")
        
        results.append({
            'Dataset': name,
            'Type': 'Ceiling_Unconstrained',
            'AUC': auc,
            'AUC_PR': ap,
            'KS': ks,
            'Gini': gini
        })
        
    pd.DataFrame(results).to_csv(METRICS_DIR / "ceiling_estimates.csv", index=False)
    print(f"Saved ceiling estimates to {METRICS_DIR}")

if __name__ == "__main__":
    benchmark_ceiling()
