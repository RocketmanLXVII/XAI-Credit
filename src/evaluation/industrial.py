import pandas as pd
import numpy as np
import xgboost as xgb
import os
import json
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from src.utils.config import PROCESSED_DATA_DIR, REPORTS_DIR, RANDOM_STATE, TARGET_COLUMN

def calculate_ks_gini(processed_df, y_prob):
    """
    Calculates KS and Gini statistics.
    KS: Max separation between TPR and FPR.
    Gini: normalized AUC (2*AUC - 1).
    """
    y_true = processed_df[TARGET_COLUMN]
    
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    
    # KS Statistic
    ks_stat = max(tpr - fpr)
    
    # Gini
    auc = roc_auc_score(y_true, y_prob)
    gini = 2 * auc - 1
    
    return ks_stat, gini, auc

def calculate_psi(expected, actual, bins=10):
    """
    Calculates Population Stability Index (PSI).
    Compares distribution of scores between 'Expected' (Train) and 'Actual' (Test/OOT).
    PSI < 0.1: Stable / Green
    PSI 0.1-0.25: Warning / Amber
    PSI > 0.25: Unstable / Red
    """
    # Break into quantiles based on Expected
    breakpoints = np.arange(0, bins + 1) / (bins) * 100
    breakpoints = np.percentile(expected, breakpoints)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    
    # Counts
    expected_counts = np.histogram(expected, breakpoints)[0]
    actual_counts = np.histogram(actual, breakpoints)[0]
    
    # Percents (add epsilon to avoid div by zero)
    def scale_percents(counts, n):
        return (counts + 1) / (n + len(counts)) # Laplacian smoothing
        
    expected_pct = scale_percents(expected_counts, len(expected))
    actual_pct = scale_percents(actual_counts, len(actual))
    
    # PSI Calculation
    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    psi = np.sum(psi_values)
    
    return psi

def run_industrial_validation():
    print("Loading Golden Model and Data...")
    
    # Load Data
    df = pd.read_csv(PROCESSED_DATA_DIR / "credit_processed.csv")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Split (Same seed as always to simulate "Production" vs "Training")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # Load Golden Params
    # If golden params exist, use them. Else default.
    params_path = REPORTS_DIR / "golden_params.json"
    if params_path.exists():
        with open(params_path, 'r') as f:
            params = json.load(f)
        print(f"Using Golden Params: {params}")
    else:
        print("Golden Params not found, using default.")
        params = {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1}

    # Train Model (Simulate Production Build)
    model = xgb.XGBClassifier(**params, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    
    # Predict
    y_prob_train = model.predict_proba(X_train)[:, 1]
    y_prob_test = model.predict_proba(X_test)[:, 1]
    
    # 1. Performance Metrics (KS, Gini) on TEST set
    ks, gini, auc = calculate_ks_gini(df.loc[y_test.index], y_prob_test)
    
    print("\n--- Industrial Performance Metrics (Test Set) ---")
    print(f"AUC:  {auc:.4f}")
    print(f"Gini: {gini:.4f}  (Target > 0.60)")
    print(f"KS:   {ks:.4f}    (Target > 0.40)")
    
    # 2. Stability Metrics (PSI)
    # Compare Train (Expected) vs Test (Actual) distribution of scores
    psi = calculate_psi(y_prob_train, y_prob_test)
    
    print("\n--- Stability Metrics ---")
    print(f"PSI (Train vs Test): {psi:.4f}")
    if psi < 0.1:
        print("Verdict: STABLE (Green)")
    elif psi < 0.25:
        print("Verdict: WARNING (Amber)")
    else:
        print("Verdict: UNSTABLE (Red)")
        
    # Save Report
    report_path = REPORTS_DIR / "industrial_report.txt"
    with open(report_path, "w") as f:
        f.write("Industrial Validation Report\n")
        f.write("============================\n")
        f.write(f"Model Configuration: {params}\n\n")
        f.write("Performance (Test Set):\n")
        f.write(f"  KS Statistic: {ks:.4f}\n")
        f.write(f"  Gini Coeff:   {gini:.4f}\n")
        f.write(f"  AUC:          {auc:.4f}\n\n")
        f.write("Stability:\n")
        f.write(f"  PSI (Train vs Test): {psi:.4f}\n")
        f.write(f"  Verdict: {'STABLE' if psi < 0.1 else 'UNSTABLE'}\n")
        
    print(f"\nReport saved to {report_path}")

if __name__ == "__main__":
    run_industrial_validation()
