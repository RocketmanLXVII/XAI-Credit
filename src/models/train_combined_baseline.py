import pandas as pd
import numpy as np
import xgboost as xgb
import os
import glob
import joblib
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from src.utils.config import DATA_DIR, REPORTS_DIR, MODELS_DIR, RANDOM_STATE

AG_DATA_DIR = DATA_DIR / "synthetic"
METRICS_DIR = REPORTS_DIR / "metrics"
MODEL_DIR = MODELS_DIR / "master_fair_xgb"

def load_combined_data():
    files = glob.glob(str(AG_DATA_DIR / "*_augmented.parquet"))
    if not files:
        files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
    
    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f))
    df = pd.concat(dfs, ignore_index=True)
    
    # Sampling to avoid OOM
    if len(df) > 50000:
        print(f"Sampling 50k from {len(df)} rows...")
        df = df.sample(50000, random_state=RANDOM_STATE)
    return df

def train_baseline():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print("Loading Combined Data...")
    df = load_combined_data()
    
    # Preprocessing
    # Domain Dummy
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    
    # Sensitive
    A = df['gender']
    y = df['target']
    
    # Features (Drop sensitive + metadata)
    drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.concat([X, source_dummy], axis=1)
    
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print("Training Fair-XGBoost Baseline...")
    estimator = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.2, reg_alpha=5, n_jobs=1, random_state=RANDOM_STATE
    )
    
    mitigator = ExponentiatedGradient(
        estimator=estimator,
        constraints=DemographicParity(difference_bound=0.01),
        eps=0.01,
        max_iter=5
    )
    
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    
    # Evaluation
    # Custom Proba
    def get_proba(mitigator, X):
        probs = np.zeros(len(X))
        for w, est in zip(mitigator.weights_, mitigator.predictors_):
            probs += w * est.predict_proba(X)[:, 1]
        return probs

    print("Evaluating...")
    y_prob = get_proba(mitigator, X_test)
    y_pred = (y_prob > 0.5).astype(int)
    
    # Aggregate Metrics
    auc = roc_auc_score(y_test, y_prob)
    
    # DPD
    def calc_dpd(pred, sens):
        r = [pred[sens==g].mean() for g in np.unique(sens)]
        return max(r) - min(r)
        
    dpd = calc_dpd(y_pred, A_test)
    
    print(f"Overall AUC: {auc:.4f}, DPD: {dpd:.4f}")
    
    # Save Metrics
    pd.DataFrame([{
        'Model': 'FairXGB_Baseline',
        'AUC': auc,
        'DPD': dpd
    }]).to_csv(METRICS_DIR / "combined_metrics.csv", index=False)
    
    # Save Model
    joblib.dump(mitigator, MODEL_DIR / "baseline_model.pkl")

if __name__ == "__main__":
    train_baseline()
