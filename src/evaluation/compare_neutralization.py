import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import glob
import os
from sklearn.metrics import roc_auc_score
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR

MODEL_DIR = MODELS_DIR / "master_fair_xgb"
REPORT_DIR = REPORTS_DIR / "proxy_analysis"

def compare_models():
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    print("Loading Models...")
    try:
        model_orig = joblib.load(MODEL_DIR / "model.pkl")
        model_neut = joblib.load(MODEL_DIR / "model_neutral.pkl")
    except FileNotFoundError as e:
        print(f"Model missing: {e}")
        return

    print("Loading Data Sample...")
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files: files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
    
    # Load sample for speed
    df_sample = pd.read_parquet(files[0]).sample(10000, random_state=42)
    
    # 1. Prepare Data for Original (Has Domain Dummies)
    source_dummy = pd.get_dummies(df_sample['source_id'], prefix='domain')
    drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
    X_orig = df_sample.drop(columns=[c for c in drop_cols if c in df_sample.columns])
    X_orig = pd.concat([X_orig, source_dummy], axis=1)
    
    # Align orig
    if hasattr(model_orig, 'predictors_'):
        cols_orig = model_orig.predictors_[0].feature_names_in_
    else:
        cols_orig = model_orig.feature_names_in_
    for c in cols_orig:
        if c not in X_orig.columns: X_orig[c] = 0
    X_orig = X_orig[cols_orig]
    
    # 2. Prepare Data for Neutral (NO Domain Dummies)
    X_neut = df_sample.drop(columns=[c for c in drop_cols if c in df_sample.columns])
    X_neut = X_neut.astype('float32') # Ensure type match if needed
    
    # 3. Evaluate
    y = df_sample['target']
    A = df_sample['gender']
    
    def get_metrics(model, X, name):
        # Proba
        probs = np.zeros(len(X))
        if hasattr(model, 'weights_'):
            for w, est in zip(model.weights_, model.predictors_):
                probs += w * est.predict_proba(X)[:, 1]
        else:
            probs = model.predict_proba(X)[:, 1]
            
        auc = roc_auc_score(y, probs)
        
        pred = (probs > 0.5).astype(int)
        r = [pred[A==g].mean() for g in np.unique(A)]
        dpd = max(r) - min(r)
        
        return {'Model': name, 'AUC': auc, 'DPD': dpd}
        
    res_orig = get_metrics(model_orig, X_orig, "Original (Frozen)")
    res_neut = get_metrics(model_neut, X_neut, "Neutralized (No Proxy)")
    
    results = pd.DataFrame([res_orig, res_neut])
    print("\nComparison Results:")
    print(results)
    results.to_csv(REPORT_DIR / "neutralization_results.csv", index=False)
    
    # 4. SHAP Comparison
    print("Generating Comparative SHAP...")
    
    # Neut Plot
    best_est = model_neut.predictors_[np.argmax(model_neut.weights_)]
    explainer = shap.TreeExplainer(best_est)
    shap_values = explainer.shap_values(X_neut)
    
    plt.figure()
    plt.title("Neutralized Model Importance (No Proxies)")
    shap.summary_plot(shap_values, X_neut, show=False)
    plt.savefig(REPORT_DIR / "shap_neutralized.png", bbox_inches='tight')
    plt.close()
    
    print("Done.")

if __name__ == "__main__":
    compare_models()
