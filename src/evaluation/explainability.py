import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
import os
import joblib
from src.utils.config import PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, TARGET_COLUMN

def run_explainability():
    print("Loading data and model...")
    data_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    df = pd.read_csv(data_path)
    X = df.drop(columns=[TARGET_COLUMN])
    
    model_path = MODELS_DIR / "xgboost_monotonic.json"
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    # SHAP Explainer
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    # Use a sample for speed
    X_sample = X.sample(n=1000, random_state=42)
    shap_values = explainer(X_sample)
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # Global Feature Importance (Bar Plot)
    plt.figure()
    shap.plots.bar(shap_values, max_display=10, show=False)
    plt.savefig(REPORTS_DIR / "shap_global_importance.png", bbox_inches='tight')
    print(f"Saved Global Importance to {REPORTS_DIR / 'shap_global_importance.png'}")
    
    # Beeswarm Plot
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=10, show=False)
    plt.savefig(REPORTS_DIR / "shap_beeswarm.png", bbox_inches='tight')
    print(f"Saved Beeswarm to {REPORTS_DIR / 'shap_beeswarm.png'}")
    
    # Local Explainability (First instance in sample)
    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.savefig(REPORTS_DIR / "shap_local_waterfall.png", bbox_inches='tight')
    print(f"Saved Local Waterfall to {REPORTS_DIR / 'shap_local_waterfall.png'}")

if __name__ == "__main__":
    run_explainability()
