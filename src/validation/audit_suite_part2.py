import pandas as pd
import numpy as np
import os
import time
from src.utils.config import DATA_DIR, REPORTS_DIR
from src.validation.system_wrapper import CreditScoringSystem

VALIDATION_DIR = REPORTS_DIR / "validation"
os.makedirs(VALIDATION_DIR, exist_ok=True)

def load_data_and_system():
    # Reuse load logic (simplified)
    # Import from part1? Or just copy-paste for robustness
    # Copy paste safe:
    import glob
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files: files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_parquet(f))
        except:
            pass
    df = pd.concat(dfs, ignore_index=True)
    
    drop_x = ['target', 'source_id', 'gender', 'age', 'is_synthetic']
    drop_x += [c for c in df.columns if c.startswith('domain_')]
    X = df.drop(columns=[c for c in drop_x if c in df.columns]).astype('float32')
    
    sys = CreditScoringSystem()
    sys.load(calibration_data=df)
    
    return df, X, sys

def run_part2():
    df, X, sys = load_data_and_system()
    y = df['target'].values
    A = df['gender'].values
    S = df['source_id'].values
    
    print("\n--- PHASE 5: Counterfactual & Recourse Quality ---")
    # Identify 300 denied
    preds = sys.predict(X, S, A)
    denied_idx = np.where(preds == 0)[0]
    
    if len(denied_idx) > 300:
        np.random.seed(42)
        sample_idx = np.random.choice(denied_idx, 300, replace=False)
    else:
        sample_idx = denied_idx
        
    print(f"Generating optimized recourse for {len(sample_idx)} denied applicants...")
    
    # Custom Gradient-based or Random Search Recourse
    # Since we have "Ensemble + Calib + Threshold", gradients are hard (step function).
    # Use "Growing Spheres" or Random Perturbation Search.
    # Simple Heuristic: Perturb numeric features by +1 std until flip?
    # Or just +Income, -Debt.
    
    results_cf = []
    stats = X.describe()
    
    total_valid = 0
    total_prox = 0
    
    for idx in sample_idx:
        x_orig = X.iloc[idx].copy()
        s_val = S[idx]
        a_val = A[idx]
        
        # Try finding a CF
        # Strategy: Increase income, reduce utilization/debt
        valid_cf = False
        proximity = 0
        sparsity = 0
        
        # Simple step search
        best_x = x_orig.copy()
        found = False
        
        for step in [1.1, 1.2, 1.5, 2.0]: # Multiply income by...
            x_new = x_orig.copy()
            if 'income' in x_new: x_new['income'] *= step
            if 'limit_bal' in x_new: x_new['limit_bal'] *= step
            
            # Predict
            # Need to reshape for predict?
            # predict wrapper takes DF or array
            # x_new is Series. Transpose.
            p = sys.predict(pd.DataFrame([x_new]), [s_val], [a_val])[0]
            if p == 1:
                best_x = x_new
                found = True
                break
                
        if found:
            # Measure dist
            dist = np.linalg.norm((best_x - x_orig) / (stats.loc['std'] + 1e-9))
            changes = (best_x != x_orig).sum()
            results_cf.append({'ID': idx, 'Valid': 1, 'Proximity': dist, 'Sparsity': changes})
        else:
            results_cf.append({'ID': idx, 'Valid': 0, 'Proximity': np.nan, 'Sparsity': 0})

    cf_df = pd.DataFrame(results_cf)
    cf_df.to_csv(VALIDATION_DIR / "counterfactual_quality.csv")
    print(f"CF Validity Rate: {cf_df['Valid'].mean():.2%}")
    print(f"Avg Proximity (Std Devs): {cf_df['Proximity'].mean():.2f}")

    print("\n--- PHASE 6: Adversarial & Gaming Risk ---")
    # Finding minimal perturbation to flip prediction
    # Inverse of CF: Flip 1 -> 0 or 0 -> 1 using minimal change
    # Focus on "Gaming": 0 -> 1 using minimal change in non-causal features?
    # Or just general sensitivity.
    
    # Let's verify robustness to random noise
    print("Testing Adversarial Robustness (Noise Injection)...")
    noise_levels = [0.01, 0.05, 0.10] # 1%, 5%, 10%
    robustness = []
    
    sample_adv = X.sample(500, random_state=99)
    sample_S = S[sample_adv.index]
    sample_A = A[sample_adv.index]
    preds_base = sys.predict(sample_adv, sample_S, sample_A)
    
    for lvl in noise_levels:
        # Add gaussian noise scaled by std
        noise = np.random.normal(0, lvl, sample_adv.shape) * stats.loc['std'].values
        X_adv = sample_adv + noise
        preds_adv = sys.predict(X_adv, sample_S, sample_A)
        
        # % Flipped
        flipped = (preds_base != preds_adv).mean()
        robustness.append({'Noise_Level': lvl, 'Flip_Rate': flipped})
        
    rob_df = pd.DataFrame(robustness)
    rob_df.to_csv(VALIDATION_DIR / "adversarial_risk.csv")
    print(rob_df)

if __name__ == "__main__":
    run_part2()
