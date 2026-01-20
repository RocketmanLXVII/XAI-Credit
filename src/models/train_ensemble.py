import pandas as pd
import numpy as np
import xgboost as xgb
import os
import glob
import joblib
import json
import time
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.model_selection import train_test_split
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR

# Frozen Config
PARAMS = {
    'n_estimators': 50,
    'max_depth': 4,
    'learning_rate': 0.2,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 5,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'n_jobs': 1
}
EPSILON = 0.01
SEEDS = [42, 43, 44]

DATA_PATH = DATA_DIR / "harmonized"
MODEL_OUT_DIR = MODELS_DIR / "ensemble_frozen"
LOG_DIR = REPORTS_DIR / "logs"

def train_ensemble():
    start_time = time.time()
    os.makedirs(MODEL_OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 1. Loading (Robust)
    print("1. Loading Datasets (Neutralized Setup)...")
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files: files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
    
    # Schema check
    sample_df = pd.read_parquet(files[0])
    keep_cols = [c for c in sample_df.columns if c not in ['is_synthetic']]
    
    dfs = []
    for f in files:
        import pyarrow.parquet as pq
        try:
            schema = pq.read_schema(f)
            available = [c for c in keep_cols if c in schema.names]
            missing = [c for c in keep_cols if c not in schema.names]
        except:
            available = keep_cols
            missing = []
            
        df_chunk = pd.read_parquet(f, columns=available)
        for c in missing:
            df_chunk[c] = 0.0
            
        fcols = df_chunk.select_dtypes('float').columns
        icols = df_chunk.select_dtypes('integer').columns
        df_chunk[fcols] = df_chunk[fcols].astype('float32')
        df_chunk[icols] = df_chunk[icols].astype('int32')
        dfs.append(df_chunk)
        
    df = pd.concat(dfs, ignore_index=True)
    
    # 2. Preprocessing (Neutralized)
    drop_cols = ['target', 'source_id', 'gender', 'age']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = X.astype('float32')
    y = df['target'].astype('int8')
    A = df['gender'].astype('int8')
    
    # Loop Seeds
    for seed in SEEDS:
        print(f"\nTraining Seed {seed}...")
        
        # Split
        X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
            X, y, A, test_size=0.2, random_state=seed, stratify=y
        )
        
        # Local Params
        current_params = PARAMS.copy()
        current_params['random_state'] = seed
        
        estimator = xgb.XGBClassifier(**current_params)
        mitigator = ExponentiatedGradient(
            estimator=estimator,
            constraints=DemographicParity(difference_bound=EPSILON),
            eps=EPSILON,
            max_iter=50
        )
        
        mitigator.fit(X_train, y_train, sensitive_features=A_train)
        
        # Save
        path = MODEL_OUT_DIR / f"model_seed_{seed}.pkl"
        joblib.dump(mitigator, path)
        print(f"Saved {path}")

    print(f"Ensemble Training Complete. Time: {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    train_ensemble()
