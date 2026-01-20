import pandas as pd
import numpy as np
import joblib
import glob
import os
import shap
import scipy.stats as ss
import matplotlib.pyplot as plt
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR

DATA_PATH = DATA_DIR / "harmonized" # Use harmonized for quick correlation check
MODEL_PATH = MODELS_DIR / "master_fair_xgb/model.pkl"
REPORT_DIR = REPORTS_DIR / "proxy_analysis"

def cramers_v(x, y):
    confusion_matrix = pd.crosstab(x, y)
    chi2 = ss.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))

def analyze_proxy():
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    print("Loading Data...")
    files = glob.glob(str(DATA_PATH / "*.parquet"))
    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f))
    df = pd.concat(dfs, ignore_index=True)
    
    # 1. Quantify Correlation
    print("Calculating Correlation (Source vs Gender)...")
    try:
        corr = cramers_v(df['source_id'], df['gender'])
        print(f"Cramer's V (Source <-> Gender): {corr:.4f}")
        
        # Save crosstab
        xtab = pd.crosstab(df['source_id'], df['gender'], normalize='index')
        print("Gender Distribution by Source:")
        print(xtab)
        xtab.to_csv(REPORT_DIR / "source_gender_crosstab.csv")
    except Exception as e:
        print(f"Correlation failed: {e}")

    # 2. Inspect Model SHAP for Domain Features
    print("Loading Model for SHAP Analysis...")
    try:
        mitigator = joblib.load(MODEL_PATH)
        # Use strongest estimator
        best_est = mitigator.predictors_[np.argmax(mitigator.weights_)]
        
        # Prepare X sample
        source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
        drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        X = pd.concat([X, source_dummy], axis=1)
        
        # Align features
        expected = best_est.feature_names_in_
        for c in expected:
            if c not in X.columns: X[c] = 0
        X = X[expected]
        
        X_sample = X.sample(1000, random_state=42)
        explainer = shap.TreeExplainer(best_est)
        shap_values = explainer.shap_values(X_sample)
        
        # Sum importance of domain_* features
        feature_names = X.columns.tolist()
        domain_idx = [i for i, c in enumerate(feature_names) if c.startswith('domain_')]
        
        if domain_idx:
            domain_importance = np.abs(shap_values[:, domain_idx]).mean()
            total_importance = np.abs(shap_values).mean()
            print(f"Mean Absolute SHAP (Domain Features): {domain_importance:.4f}")
            print(f"Mean Absolute SHAP (Total): {total_importance:.4f}")
            print(f"Domain Contribution Ratio: {domain_importance/total_importance:.2%}")
            
            # Save plot
            plt.figure()
            shap.summary_plot(shap_values, X_sample, show=False)
            plt.savefig(REPORT_DIR / "shap_with_domain.png", bbox_inches='tight')
            plt.close()
        else:
            print("No domain features found in model!")
            
    except Exception as e:
        print(f"SHAP Analysis failed: {e}")

if __name__ == "__main__":
    analyze_proxy()
