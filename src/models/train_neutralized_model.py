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

# Frozen Configuration (Exact same as before)
PARAMS = {
    'n_estimators': 50,
    'max_depth': 4,
    'learning_rate': 0.2,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 5,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'n_jobs': 1,
    'random_state': 42
}
EPSILON = 0.01

DATA_PATH = DATA_DIR / "harmonized"
MODEL_OUT_DIR = MODELS_DIR / "master_fair_xgb"
LOG_DIR = REPORTS_DIR / "logs"

def train_neutralized():
    start_time = time.time()
    os.makedirs(MODEL_OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 1. Loading Datasets (Same robust logic)
    print("1. Loading Datasets (FULL SIZE) for Neutralized Training...")
    files = glob.glob(str(DATA_DIR / "synthetic" / "*augmented.parquet"))
    if not files:
        files = glob.glob(str(DATA_DIR / "harmonized" / "*.parquet"))
        
    # Read sample for schema
    sample_df = pd.read_parquet(files[0])
    all_cols = sample_df.columns.tolist()
    keep_cols = [c for c in all_cols if c not in ['is_synthetic']]
    
    dfs = []
    for f in files:
        print(f" - Loading {os.path.basename(f)}...")
        
        # Robust Schema Check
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
        
        # Downcast
        fcols = df_chunk.select_dtypes('float').columns
        icols = df_chunk.select_dtypes('integer').columns
        df_chunk[fcols] = df_chunk[fcols].astype('float32')
        df_chunk[icols] = df_chunk[icols].astype('int32')
        
        dfs.append(df_chunk)
        
    df = pd.concat(dfs, ignore_index=True)
    
    # 2. Preprocessing - THE CHANGE IS HERE
    print("2. Preprocessing (NEUTRALIZED)...")
    
    # DO NOT create domain dummies
    # source_dummy = pd.get_dummies(df['source_id'], prefix='domain') 
    
    # Drop source_id and protected features from X
    drop_cols = ['target', 'source_id', 'gender', 'age']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # NOTE: NO domain columns added. Model sees only canonical features.
    
    X = X.astype('float32')
    y = df['target'].astype('int8')
    A = df['gender'].astype('int8')
    
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Training
    print("3. Training Neutralized Model...")
    estimator = xgb.XGBClassifier(**PARAMS)
    
    mitigator = ExponentiatedGradient(
        estimator=estimator,
        constraints=DemographicParity(difference_bound=EPSILON),
        eps=EPSILON,
        max_iter=50
    )
    
    mitigator.fit(X_train, y_train, sensitive_features=A_train)
    
    # 4. Save
    print("4. Saving Neutralized Artifacts...")
    joblib.dump(mitigator, MODEL_OUT_DIR / "model_neutral.pkl")
    
    print(f"Training Complete. Time: {time.time() - start_time:.2f}s")
    
    # Quick Eval
    def get_proba(mitigator, X):
         probs = np.zeros(len(X))
         if hasattr(mitigator, 'weights_'):
             for w, est in zip(mitigator.weights_, mitigator.predictors_):
                 probs += w * est.predict_proba(X)[:, 1]
         else:
             probs = mitigator.predict_proba(X)[:, 1]
         return probs
         
    y_prob = get_proba(mitigator, X_test)
    
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_test, y_prob)
    
    pred = (y_prob > 0.5).astype(int)
    r = [pred[A_test==g].mean() for g in np.unique(A_test)]
    dpd = max(r) - min(r)
    
    print(f"Neutralized Results -> AUC: {auc:.4f}, DPD: {dpd:.4f}")

if __name__ == "__main__":
    train_neutralized()
