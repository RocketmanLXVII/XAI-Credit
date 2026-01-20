import pandas as pd
import numpy as np
import xgboost as xgb
import os
import glob
import joblib
import optuna
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from src.utils.config import DATA_DIR, REPORTS_DIR, MODELS_DIR, RANDOM_STATE

AG_DATA_DIR = DATA_DIR / "synthetic"
MODEL_DIR = MODELS_DIR / "advanced_fair_xgb"

def load_combined_data():
    files = glob.glob(str(AG_DATA_DIR / "*_augmented.parquet"))
    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f))
    return pd.concat(dfs, ignore_index=True)

def objective(trial):
    # Load Data (Cached via global or efficient load)
    # For HPO, we should probably pass X_train, y_train, etc.
    # Placeholder for structure
    pass

def train_advanced_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print("Loading Data for Advanced Training...")
    df = load_combined_data()
    
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.concat([X, source_dummy], axis=1)
    y = df['target']
    A = df['gender']
    
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # Tighter Constraints & Regularization
    print("Training with Epsilon=0.005...")
    estimator = xgb.XGBClassifier(
        n_estimators=150, 
        max_depth=4, 
        learning_rate=0.1, 
        reg_alpha=10, # Stronger regularization for stability
        n_jobs=1, 
        random_state=RANDOM_STATE
    )
    
    mitigator = ExponentiatedGradient(
        estimator=estimator,
        constraints=DemographicParity(difference_bound=0.005), # Stricter
        eps=0.005,
        max_iter=10
    )
    
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    
    # Eval
    def get_proba(mitigator, X):
        probs = np.zeros(len(X))
        for w, est in zip(mitigator.weights_, mitigator.predictors_):
            probs += w * est.predict_proba(X)[:, 1]
        return probs

    y_prob = get_proba(mitigator, X_test)
    y_pred = (y_prob > 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    
    def calc_dpd(pred, sens):
        r = [pred[sens==g].mean() for g in np.unique(sens)]
        return max(r) - min(r)
    
    dpd = calc_dpd(y_pred, A_test)
    print(f"Advanced Model -> AUC: {auc:.4f}, DPD: {dpd:.4f}")
    
    joblib.dump(mitigator, MODEL_DIR / "advanced_model.pkl")

if __name__ == "__main__":
    train_advanced_model()
