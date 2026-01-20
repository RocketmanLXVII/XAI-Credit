import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
import os
import joblib
from src.utils.config import PROCESSED_DATA_DIR, REPORTS_DIR, RANDOM_STATE, TARGET_COLUMN

# Re-use Wrapper (Must match exactly to load pickles, but since we are re-training, just defining it)
class XGBoostWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, **kwargs):
        self.model = xgb.XGBClassifier(**kwargs)
        self.kwargs = kwargs
    def fit(self, X, y, sample_weight=None):
        self.model.fit(X, y, sample_weight=sample_weight, verbose=False)
        self.classes_ = self.model.classes_
        return self
    def predict(self, X): return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)
    def set_params(self, **params):
        self.kwargs.update(params)
        self.model = xgb.XGBClassifier(**self.kwargs)
        return self
    def get_params(self, deep=True): return self.kwargs

def calculate_lipschitz_stability(model, X_sample, epsilon=0.01):
    """
    Approximates local Lipschitz constant of the explanation function.
    L(x) = || phi(x) - phi(x+e) || / || e ||
    """
    # Access the underlying XGBoost model from Fairlearn > Wrapper > XGBClassifier
    # Fairlearn stores the trained estimator in `model.estimator`
    # Our wrapper stores the XGB in `model.estimator.model`
    
    # IMPORTANT: ExponentiatedGradient returns a randomized classifier of SEVERAL estimators.
    # It does NOT return a single estimator if we use Mitigator.predict. 
    # However, usually we can inspect the 'best' or 'last' estimator for explanation purposes, 
    # or the weighted ensemble.
    
    # Fairlearn's Mitigator exposes `predictors_` and `weights_`.
    # For simplicity in XAI, we often explain the dominant predictor.
    
    try:
        # Get the predictor with the highest weight
        best_idx = np.argmax(model.weights_)
        best_estimator = model.predictors_[best_idx]
        print(f"Explaining the dominant estimator (weight={model.weights_[best_idx]:.2f})...")
        
        # This best_estimator is our XGBoostWrapper
        xgb_model = best_estimator.model 
        
        explainer = shap.TreeExplainer(xgb_model)
    except Exception as e:
        print(f"Error accessing underlying model for SHAP: {e}")
        return np.nan
    
    # Original explanations
    shap_orig = explainer.shap_values(X_sample)
    
    # Perturbed input
    noise = np.random.normal(0, epsilon, X_sample.shape)
    X_perturbed = X_sample + noise
    
    # Perturbed explanations
    shap_perturbed = explainer.shap_values(X_perturbed)
    
    # Calculate Norms
    diff_norms = np.linalg.norm(shap_orig - shap_perturbed, axis=1)
    input_diff_norms = np.linalg.norm(noise, axis=1)
    
    # Stability Score
    lipschitz = diff_norms / (input_diff_norms + 1e-9)
    
    return np.mean(lipschitz)

def run_stability_experiment():
    print("Loading data...")
    df = pd.read_csv(PROCESSED_DATA_DIR / "credit_processed.csv")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    S = df['sex'] if 'sex' in df.columns else df['age_group']
    
    X_train, X_test, y_train, y_test, S_train, S_test = train_test_split(
        X, y, S, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Re-train to ensure we have the live objects
    print("Re-training Fair-XGBoost for Stability Analysis...")
    constraint = DemographicParity()
    base_est = XGBoostWrapper(
        n_estimators=50, 
        max_depth=3, 
        learning_rate=0.1, 
        n_jobs=1,
        random_state=RANDOM_STATE
    )
    mitigator = ExponentiatedGradient(
        estimator=base_est, 
        constraints=constraint, 
        eps=0.01,
        max_iter=10 
    )
    mitigator.fit(X_train, y_train, sensitive_features=S_train)

    X_sample = X_test.sample(n=100, random_state=RANDOM_STATE)
    
    print("Calculating Explanation Stability (Lipschitz)...")
    stability_score = calculate_lipschitz_stability(mitigator, X_sample)
    
    print(f"Average Lipschitz Stability Score: {stability_score:.4f}")
    
    # Save Metrics
    with open(REPORTS_DIR / "stability_metrics.txt", "w") as f:
        f.write(f"Explanation Stability (Lipschitz Constant Estimate): {stability_score:.4f}\n")
        f.write("(Lower is more stable)\n")
    print(f"Saved stability metrics to {REPORTS_DIR / 'stability_metrics.txt'}")

if __name__ == "__main__":
    run_stability_experiment()
