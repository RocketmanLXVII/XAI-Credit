import pandas as pd
import numpy as np
import xgboost as xgb
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, ClassifierMixin
import joblib
import os
from src.utils.config import PROCESSED_DATA_DIR, MODELS_DIR, RANDOM_STATE, TARGET_COLUMN

# 1. XGBoost Wrapper for Fairlearn
class XGBoostWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, **kwargs):
        self.model = xgb.XGBClassifier(**kwargs)
        # Store kwargs to re-init if needed (sklearn requirement strictness varies)
        self.kwargs = kwargs

    def fit(self, X, y, sample_weight=None):
        # Fairlearn passes sample_weight in fit
        self.model.fit(X, y, sample_weight=sample_weight, verbose=False)
        self.classes_ = self.model.classes_
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
        
    def get_params(self, deep=True):
        return self.kwargs

    def set_params(self, **params):
        self.kwargs.update(params)
        self.model = xgb.XGBClassifier(**self.kwargs)
        return self

def train_fairness_constrained_model():
    print("Loading processed data...")
    data_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    df = pd.read_csv(data_path)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Sensitive Feature
    if 'sex' not in df.columns:
         # Fallback if sex isn't there (it should be)
         S = df['age_group'] 
    else:
         S = df['sex']
    
    # Split
    X_train, X_test, y_train, y_test, S_train, S_test = train_test_split(
        X, y, S, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # No scaling needed for XGBoost, but safe to leave if pipeline expects
    # We will pass raw trees
    
    # Constraint
    constraint = DemographicParity()
    
    # Base Estimator: Shallow trees to prevents overfitting to re-weights
    print("Initializing Fair-XGBoost...")
    base_est = XGBoostWrapper(
        n_estimators=50, 
        max_depth=3, 
        learning_rate=0.1, 
        n_jobs=1,
        random_state=RANDOM_STATE
    )
    
    print("Training Exponentiated Gradient with XGBoost...")
    mitigator = ExponentiatedGradient(
        estimator=base_est, 
        constraints=constraint, 
        eps=0.01,   # Allowed violation < 1%
        max_iter=20 # Iterations of re-weighting
    )
    
    mitigator.fit(X_train, y_train, sensitive_features=S_train)
    
    # Evaluation
    # ExponentiatedGradient.predict returns randomized predictions by default
    y_pred = mitigator.predict(X_test)
    
    # AUC is tricky with randomized classifier. 
    # Use accuracy/selection rate for fairness check.
    # For AUC, we can try to get underlying predictors if needed, but standard predict is 0/1.
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Fair-XGB Accuracy: {acc:.4f}")
    
    # Fairness Metrics
    metrics = {
        'selection_rate': lambda y_t, y_p: y_p.mean(),
        'accuracy': accuracy_score
    }
    
    mf = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=S_test
    )
    
    print("\nMetrics by Group (Test Set):")
    print(mf.by_group)
    
    diff = mf.difference(method='between_groups')['selection_rate']
    print(f"Demographic Parity Difference: {diff:.4f}")
    
    # Save
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(mitigator, MODELS_DIR / "fairness_constrained_xgboost.pkl")
    print(f"Saved model to {MODELS_DIR / 'fairness_constrained_xgboost.pkl'}")

if __name__ == "__main__":
    train_fairness_constrained_model()
