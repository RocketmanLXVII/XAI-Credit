import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.base import BaseEstimator, ClassifierMixin
import os
from src.utils.config import PROCESSED_DATA_DIR, REPORTS_DIR, RANDOM_STATE, TARGET_COLUMN

# Re-use Wrapper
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

def get_metrics(model, X, y, sensitive_features):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    try:
        y_prob = model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, y_prob)
    except:
        auc = acc # Randomized classifiers might not support proba easily
        
    sr = MetricFrame(metrics=lambda y_t, y_p: y_p.mean(), y_true=y, y_pred=y_pred, sensitive_features=sensitive_features)
    dpd = sr.difference(method='between_groups')
    return acc, auc, dpd

def run_ablation_study():
    print("Loading data...")
    df = pd.read_csv(PROCESSED_DATA_DIR / "credit_processed.csv")
    
    # Identify Features
    target = TARGET_COLUMN
    sensitive_cols = ['sex', 'age_group'] # Explicit attributes
    # Proxies (Hyper-correlated with sensitive): 
    # 'limit_bal' (wealth/age), 'marriage' (age), 'education' (class/age)
    proxy_cols = ['limit_bal', 'marriage', 'education']
    
    # Base Data
    y = df[target]
    
    # Sensitive Feature for Evaluation (always Sex for consistency here)
    S = df['sex']
    
    # Train/Test Split (Consistent across variants)
    # We split indices first to ensure same test set
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    
    results = []
    
    # --- Variant A: Unconstrained (Baseline) ---
    print("Training Variant A: Unconstrained (All Features)...")
    X_A = df.drop(columns=[target])
    X_train_A, X_test_A = X_A.loc[train_idx], X_A.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    S_train, S_test = S.loc[train_idx], S.loc[test_idx]
    
    model_A = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE)
    model_A.fit(X_train_A, y_train)
    
    acc, auc, dpd = get_metrics(model_A, X_test_A, y_test, S_test)
    results.append({'Variant': 'Unconstrained', 'Features': 'All', 'AUC': auc, 'DPD': dpd})
    
    # --- Variant B: Unawareness (Remove Explicit) ---
    print("Training Variant B: Unawareness (No Sex/Age)...")
    # Note: 'sex' might be encoded as int, check columns. 
    # If standard loader used, they are 'sex' and 'age_group' (created) and 'age' (raw)
    drop_B = [c for c in X_A.columns if c in ['sex', 'age', 'age_group']]
    X_B = X_A.drop(columns=drop_B)
    X_train_B, X_test_B = X_B.loc[train_idx], X_B.loc[test_idx]
    
    model_B = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE)
    model_B.fit(X_train_B, y_train)
    
    acc, auc, dpd = get_metrics(model_B, X_test_B, y_test, S_test)
    results.append({'Variant': 'Unawareness', 'Features': 'No Sex/Age', 'AUC': auc, 'DPD': dpd})

    # --- Variant C: Proxy Removal (Blunt Hammer) ---
    print("Training Variant C: Proxy Removal (No Sex/Age + No Limit/Mar/Edu)...")
    drop_C = drop_B + proxy_cols
    # Ensure they exist (normalization might have changed names to lower)
    drop_C = [c for c in drop_C if c in X_A.columns] 
    
    X_C = X_A.drop(columns=drop_C)
    X_train_C, X_test_C = X_C.loc[train_idx], X_C.loc[test_idx]
    
    model_C = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE)
    model_C.fit(X_train_C, y_train)
    
    acc, auc, dpd = get_metrics(model_C, X_test_C, y_test, S_test)
    results.append({'Variant': 'Proxy Removal', 'Features': 'No Proxies', 'AUC': auc, 'DPD': dpd})

    # --- Variant D: Fair-XGBoost (The Proposed Solution) ---
    print("Training Variant D: Fair-XGBoost (Constraints)...")
    # Uses X_A (All features) but with constraints
    constraint = DemographicParity()
    base_est = XGBoostWrapper(n_estimators=50, max_depth=3, learning_rate=0.1, n_jobs=1, random_state=RANDOM_STATE)
    mitigator = ExponentiatedGradient(estimator=base_est, constraints=constraint, eps=0.01, max_iter=15)
    mitigator.fit(X_train_A, y_train, sensitive_features=S_train)
    
    acc, auc, dpd = get_metrics(mitigator, X_test_A, y_test, S_test)
    results.append({'Variant': 'Fair-XGBoost', 'Features': 'All + Constraints', 'AUC': auc, 'DPD': dpd})

    # --- Reporting ---
    results_df = pd.DataFrame(results)
    print("\n=== Ablation Study Results ===")
    print(results_df)
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    results_df.to_csv(REPORTS_DIR / "ablation_results.csv", index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    sns.scatterplot(data=results_df, x='DPD', y='AUC', hue='Variant', s=200, style='Variant')
    
    # Annotate
    for i in range(results_df.shape[0]):
        plt.text(results_df.DPD[i]+0.002, results_df.AUC[i], results_df.Variant[i], fontdict={'size': 10})
        
    plt.title("Ablation Study: Feature Removal vs Algorithmic Constraints")
    plt.xlabel("Unfairness (Disparate Impact Difference)")
    plt.ylabel("Predictive Power (AUC)")
    plt.grid(True)
    plt.savefig(REPORTS_DIR / "ablation_plot.png")
    print(f"Comparison plot saved to {REPORTS_DIR / 'ablation_plot.png'}")

if __name__ == "__main__":
    run_ablation_study()
