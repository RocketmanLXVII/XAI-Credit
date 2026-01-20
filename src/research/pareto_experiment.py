import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, ClassifierMixin
import os
from src.utils.config import PROCESSED_DATA_DIR, REPORTS_DIR, RANDOM_STATE, TARGET_COLUMN

# Re-use the wrapper
class XGBoostWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, **kwargs):
        self.model = xgb.XGBClassifier(**kwargs)
        self.kwargs = kwargs

    def fit(self, X, y, sample_weight=None):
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

def run_pareto_experiment():
    print("Loading data...")
    df = pd.read_csv(PROCESSED_DATA_DIR / "credit_processed.csv")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Sensitive Feature
    S = df['sex'] if 'sex' in df.columns else df['age_group']
    
    X_train, X_test, y_train, y_test, S_train, S_test = train_test_split(
        X, y, S, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # Define Epsilon Grid (Allowed Fairness Violation)
    eps_values = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 1.0]
    results = []
    
    print("Starting Pareto Frontier Experiment...")
    
    # 1. Unconstrained Baseline
    print("Training Unconstrained Baseline...")
    base_model = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE)
    base_model.fit(X_train, y_train)
    y_pred_base = base_model.predict(X_test)
    
    acc_base = accuracy_score(y_test, y_pred_base)
    mf_base = MetricFrame(metrics=accuracy_score, y_true=y_test, y_pred=y_pred_base, sensitive_features=S_test)
    # Using selection rate for DPD
    sr_base = MetricFrame(metrics=lambda y_t, y_p: y_p.mean(), y_true=y_test, y_pred=y_pred_base, sensitive_features=S_test)
    dpd_base = sr_base.difference(method='between_groups')
    
    results.append({
        'Epsilon': 'Unconstrained',
        'Accuracy': acc_base,
        'DPD': dpd_base,
        'Model': 'Unconstrained XGB'
    })
    
    # 2. Constrained Models
    for eps in eps_values:
        print(f"Training Fair-XGB (eps={eps})...")
        constraint = DemographicParity()
        base_est = XGBoostWrapper(n_estimators=50, max_depth=3, learning_rate=0.1, n_jobs=1, random_state=RANDOM_STATE)
        
        mitigator = ExponentiatedGradient(
            estimator=base_est, 
            constraints=constraint, 
            eps=eps,
            max_iter=15 # Speed up for grid search
        )
        
        try:
            mitigator.fit(X_train, y_train, sensitive_features=S_train)
            y_pred = mitigator.predict(X_test)
            
            acc = accuracy_score(y_test, y_pred)
            sr = MetricFrame(metrics=lambda y_t, y_p: y_p.mean(), y_true=y_test, y_pred=y_pred, sensitive_features=S_test)
            dpd = sr.difference(method='between_groups')
            
            results.append({
                'Epsilon': eps,
                'Accuracy': acc,
                'DPD': dpd,
                'Model': 'Fair-XGB'
            })
        except Exception as e:
            print(f"Failed for eps={eps}: {e}")

    # Save Results
    results_df = pd.DataFrame(results)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    results_df.to_csv(REPORTS_DIR / "pareto_results.csv", index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Plot Fair Points
    fair_points = results_df[results_df['Model'] == 'Fair-XGB']
    plt.plot(fair_points['DPD'], fair_points['Accuracy'], marker='o', linestyle='-', label='Fair-XGB Frontier')
    
    # Plot Unconstrained
    unconstrained = results_df[results_df['Model'] == 'Unconstrained XGB']
    plt.scatter(unconstrained['DPD'], unconstrained['Accuracy'], color='red', marker='*', s=200, label='Unconstrained Baseline')
    
    plt.xlabel('Disparate Impact Difference (Lower is Fairer)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Fairness Pareto Frontier')
    plt.legend()
    plt.grid(True)
    
    plt.savefig(REPORTS_DIR / "pareto_frontier.png")
    print(f"Pareto plot saved to {REPORTS_DIR / 'pareto_frontier.png'}")

if __name__ == "__main__":
    run_pareto_experiment()
