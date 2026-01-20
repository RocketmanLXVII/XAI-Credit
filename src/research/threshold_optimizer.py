import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score
from src.utils.config import MODELS_DIR, REPORTS_DIR, RANDOM_STATE

MODEL_PATH = MODELS_DIR / "master_fair_xgb/master_model.pkl"

def optimize_thresholds(df):
    """
    Finds group-specific thresholds t_g such that P(pred=1 | A=g) is equal across groups.
    """
    model = joblib.load(MODEL_PATH)
    
    # X, A, y extraction... (assume preprocessed for now or reuse loader)
    # Placeholder logic
    
    groups = df['gender'].unique()
    # Precompute probas
    drop_cols = ['target', 'source_id', 'is_synthetic', 'gender', 'age']
    source_dummy = pd.get_dummies(df['source_id'], prefix='domain')
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.concat([X, source_dummy], axis=1)
    
    # Align features to model
    # The model might have been trained on a subset that missed some domains.
    # We must ensure X has exactly the same columns.
    
    # Unwrap if wrapped in Fairlearn
    if hasattr(model, 'estimator'):
        # For ExponentiatedGradient
        # The predictors are in model.predictors_.
        # Use the first predictor to get feature names.
        booster = model.predictors_[0]
    else:
        booster = model
        
    expected_cols = booster.feature_names_in_
    
    # Add missing
    for c in expected_cols:
        if c not in X.columns:
            X[c] = 0
            
    # Drop extra
    X = X[expected_cols]
    
    # Predict
    # We need the custom proba getter again. Duplication is tech debt, but fast for now.
    def get_proba(mitigator, X):
         probs = np.zeros(len(X))
         for w, est in zip(mitigator.weights_, mitigator.predictors_):
             probs += w * est.predict_proba(X)[:, 1]
         return probs

    print("Predicting probas...")
    y_prob = get_proba(model, X)
    y_true = df['target'].values
    A = df['gender'].values
    
    # Grid Search
    # Simplified: Threshold global t0, and adjustment dt for group 1.
    # t1 = t0 + dt
    best_score = -1
    best_config = None
    
    thresholds = np.linspace(0.3, 0.7, 20)
    adjustments = np.linspace(-0.1, 0.1, 21)
    
    print("Optimizing thresholds...")
    for t in thresholds:
        for dt in adjustments:
            # Apply
            # Group 0 uses t
            # Group 1 uses t + dt
            # (Assuming binary gender for prototype. In real world, dict of thresholds)
            
            t0 = t
            t1 = t + dt
            
            mask0 = (A == 0)
            mask1 = (A == 1)
            
            pred = np.zeros_like(y_prob)
            pred[mask0] = (y_prob[mask0] > t0).astype(int)
            pred[mask1] = (y_prob[mask1] > t1).astype(int)
            
            # Check Fairness
            pr0 = pred[mask0].mean()
            pr1 = pred[mask1].mean()
            dpd = abs(pr0 - pr1)
            
            if dpd <= 0.01:
                # Valid. Maximize Acc/AUC?
                # Using Accuracy for threshold selection proxy
                acc = (pred == y_true).mean()
                if acc > best_score:
                    best_score = acc
                    best_config = (t0, t1, dpd)
                    
    print(f"Optimization Complete.")
    print(f"Best Configuration: Group0 > {best_config[0]:.3f}, Group1 > {best_config[1]:.3f}")
    print(f"Resulting DPD: {best_config[2]:.4f}, Accuracy: {best_score:.4f}")
    
    # Save
    with open(REPORTS_DIR / "post_process_thresholds.txt", "w") as f:
        f.write(f"Group0:{best_config[0]}\n")
        f.write(f"Group1:{best_config[1]}\n")
    
    return best_config

if __name__ == "__main__":
    from src.models.train_combined_baseline import load_combined_data
    print("Loading Validation Data...")
    df = load_combined_data().sample(10000, random_state=RANDOM_STATE) # Fast optimization
    optimize_thresholds(df)
