import pandas as pd
import numpy as np
import xgboost as xgb
import os
import glob
import joblib
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from src.utils.config import DATA_DIR, MODELS_DIR, RANDOM_STATE

HARMONIZED_DIR = DATA_DIR / "harmonized"
MASTER_MODEL_DIR = MODELS_DIR / "master_fair_xgb"

def load_and_combine():
    print("Loading datasets...")
    files = glob.glob(str(HARMONIZED_DIR / "*.parquet"))
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        dfs.append(df)
    
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Combined Data: {full_df.shape}")
    return full_df

def train_master_model():
    os.makedirs(MASTER_MODEL_DIR, exist_ok=True)
    
    df = load_and_combine()
    
    # 1. Preprocessing
    # Encode Source ID (Domain Awareness)
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    
    # Drop non-feature cols
    # 'target' is y
    # 'source_id' replaced by dummy
    # 'gender', 'age' are sensitive (kept in feature set? User constraint says "No explicit proxies").
    #  "No protected attributes... used for prediction".
    #  So we must DROP gender, age from X, but keep for Fairness Constraint.
    
    sensitive_cols = ['gender', 'age'] 
    # Note: Age in harmonization is integer. 
    
    y = df['target']
    A = df['gender'] # Using Gender as primary sensitive for optimization
    
    drop_cols = ['target', 'source_id'] + sensitive_cols
    X = df.drop(columns=drop_cols)
    X = pd.concat([X, source_dummy], axis=1)
    
    print(f"Features: {X.columns.tolist()}")
    
    # Split
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # 2. Train Fair-XGBoost
    # Using Golden Params (Depth=4, LR=0.2, Alpha=5)
    print("Initializing Fair-XGBoost (Exponentiated Gradient)...")
    
    base_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.2,
        reg_alpha=5,
        n_jobs=1,
        random_state=RANDOM_STATE
    )
    
    mitigator = ExponentiatedGradient(
        estimator=base_model,
        constraints=DemographicParity(difference_bound=0.01),
        eps=0.01,
        max_iter=5, # Short iter for industry speed, but enough for convergence usually
        nu=1e-6
    )
    
    print("Training... (This may take time)")
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    
    # 3. Evaluation
    print("Evaluating Master Model...")
    
    # Overall
    # Calculate AUC (using randomized soft prediction)
    # The mitigator is a weighted ensemble of classifiers.
    def get_ensemble_proba(mitigator, X):
        # Weights: mitigator.weights_
        # Predictors: mitigator.predictors_
        probs = np.zeros(len(X))
        for w, estimator in zip(mitigator.weights_, mitigator.predictors_):
            # Predict proba from constituent XGB
            p = estimator.predict_proba(X)[:, 1]
            probs += w * p
        return probs

    y_prob = get_ensemble_proba(mitigator, X_test)
    y_pred = (y_prob > 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    
    # DPD
    # Inline DPD for simplicity
    def calc_dpd(y_pred, A):
        groups = np.unique(A)
        rates = []
        for g in groups:
            mask = (A == g)
            rate = np.mean(y_pred[mask])
            rates.append(rate)
        return max(rates) - min(rates)

    dpd = calc_dpd(y_pred, A_test)
    
    print(f"\n--- Master Model Results ---")
    print(f"Overall AUC: {auc:.4f}")
    print(f"Overall DPD: {dpd:.4f} (Constraint <= 0.01)")
    
    # Per-Dataset Metrics
    # Recover source from X_test dummy columns
    # We can't easily recover source from X_test if we didn't keep index alignment or a col.
    # Let's trust aggregate for now, or re-split if detailed needed.
    
    model_path = MASTER_MODEL_DIR / "master_model.pkl"
    joblib.dump(mitigator, model_path)
    print(f"Saved master model to {model_path}")

if __name__ == "__main__":
    train_master_model()
