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
from src.utils.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE

# Frozen Configuration
PARAMS = {
    'n_estimators': 50,
    'max_depth': 4,
    'learning_rate': 0.2,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 5,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'n_jobs': 1,  # Deterministic
    'random_state': 42
}
EPSILON = 0.01
CONSTRAINT = 'Demographic Parity'

DATA_PATH = DATA_DIR / "harmonized"
MODEL_OUT_DIR = MODELS_DIR / "master_fair_xgb"
LOG_DIR = REPORTS_DIR / "logs"

def train_frozen():
    start_time = time.time()
    os.makedirs(MODEL_OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Data Loading with Memory Optimization
    print("1. Loading Datasets (FULL SIZE) with Memory Optimization...")
    
    # 1. Prefer augmented synthetic data
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files:
        print(" ! Augmented data not found. Falling back to Harmonized (Raw).")
        files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
        
    if not files:
        raise FileNotFoundError("No data found in synthetic/ or harmonized/!")
        
    # Define Schema explicitly to load ONLY what we need
    # This prevents loading 'unnamed' or extra metadata columns that bloat memory
    # Load one file partial to get schema
    sample_df = pd.read_parquet(files[0])
    all_cols = sample_df.columns.tolist()
    
    # Keep targets + source info
    keep_cols = [c for c in all_cols if c not in ['is_synthetic']] 
    # 'is_synthetic' is useful for analysis but maybe not for final model if we treat all equal?
    # User said "Train on all". We can drop it to save RAM.
    
    dfs = []
    for f in files:
        print(f" - Loading {os.path.basename(f)}...")
        
        # Robust Loading: Check available columns first
        # We cannot assume all files have all 'keep_cols' due to harmonization gaps
        try:
             # Read schema only
             schema = pd.read_parquet(f, columns=[]).columns # trick to get nothing? No, simple read_parquet is lazy?
             # Better: use pyarrow
             import pyarrow.parquet as pq
             schema = pq.read_schema(f)
             available = [c for c in keep_cols if c in schema.names]
             missing = [c for c in keep_cols if c not in schema.names]
        except Exception as e:
             # Fallback if pyarrow issue, just try read
             print(f"   ! Schema check failed: {e}. Trying full read...")
             available = keep_cols
             missing = []

        # Load available
        df_chunk = pd.read_parquet(f, columns=available)
        
        # Backfill missing
        for c in missing:
            df_chunk[c] = 0
            df_chunk[c] = df_chunk[c].astype('float32')
        
        # Reorder to match keep_cols exactly for concatenation safety
        # (concat handles alignment, but explicit is good)
        
        # Optimization: Downcast types immediately
        fcols = df_chunk.select_dtypes('float').columns
        icols = df_chunk.select_dtypes('integer').columns
        
        df_chunk[fcols] = df_chunk[fcols].astype('float32')
        df_chunk[icols] = df_chunk[icols].astype('int32')
        
        dfs.append(df_chunk)
        
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total Rows: {len(df)}")
    print(f"Memory Usage: {df.memory_usage().sum() / 1e9:.2f} GB")
    
    # Preprocessing
    print("2. Preprocessing...")
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain', dtype='int8') # int8 for dummies
    drop_cols = ['target', 'source_id', 'gender', 'age'] # Drop from features
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.concat([X, source_dummy], axis=1)
    
    # Ensure X is float32
    X = X.astype('float32')
    
    y = df['target'].astype('int8')
    A = df['gender'].astype('int8')
    
    # Train/Test Split (Fixed Seed)
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=42, stratify=y
    )
    
    # Estimator
    print("3. Initializing Frozen Model...")
    estimator = xgb.XGBClassifier(**PARAMS)
    
    mitigator = ExponentiatedGradient(
        estimator=estimator,
        constraints=DemographicParity(difference_bound=EPSILON),
        eps=EPSILON,
        max_iter=50 # Allow alignment
    )
    
    # Train
    print("4. Training Master Fair-XGBoost...")
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    
    # Save Artifacts
    print("5. Saving Artifacts...")
    # Pickle
    joblib.dump(mitigator, MODEL_OUT_DIR / "model.pkl")
    
    # JSON Metadata & Weights
    model_json = {
        'config': PARAMS,
        'fairness': {'constraint': CONSTRAINT, 'epsilon': EPSILON},
        'ensemble_weights': mitigator.weights_.tolist() if hasattr(mitigator, 'weights_') else [],
        'n_predictors': len(mitigator.predictors_) if hasattr(mitigator, 'predictors_') else 1,
        'feature_names': list(X.columns)
    }
    with open(MODEL_OUT_DIR / "model.json", "w") as f:
        json.dump(model_json, f, indent=2)
        
    print(f"Training Complete. Time: {time.time() - start_time:.2f}s")
    print(f"Artifacts saved to {MODEL_OUT_DIR}")

if __name__ == "__main__":
    train_frozen()
