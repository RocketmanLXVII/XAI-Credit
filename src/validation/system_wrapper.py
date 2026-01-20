import pandas as pd
import numpy as np
import joblib
import glob
import os
from sklearn.isotonic import IsotonicRegression
from src.utils.config import DATA_DIR, MODELS_DIR

MODEL_DIR = MODELS_DIR / "ensemble_frozen"

class CreditScoringSystem:
    def __init__(self):
        self.models = []
        self.calibrators = {}
        self.thresholds = {'Group0': 0.200, 'Group1': 0.092} # Hardcoded from Phase 7 Result
        self.loaded = False
        
    def load(self, calibration_data=None):
        """
        Load models and fit calibrators (since they weren't pickled).
        calibration_data: DataFrame containing 'target', 'source_id', and features.
                         Used to fit the Isotonic Regression layers.
        """
        # 1. Load Ensemble
        seeds = [42, 43, 44]
        self.models = []
        for seed in seeds:
            path = MODEL_DIR / f"model_seed_{seed}.pkl"
            try:
                self.models.append(joblib.load(path))
            except Exception as e:
                print(f"Warning: Failed to load seed {seed}: {e}")
                
        if not self.models:
            raise ValueError("No models loaded!")
            
        # 2. Fit Calibrators (if data provided)
        if calibration_data is not None:
            self._fit_calibrators(calibration_data)
        
        self.loaded = True
        
    def _fit_calibrators(self, df):
        # Generate raw ensemble scores
        drop_cols = ['target', 'source_id', 'gender', 'age', 'is_synthetic']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns]).astype('float32')
        y = df['target'].values
        S = df['source_id'].values
        
        raw_probs = self._get_raw_ensemble_probs(X)
        
        domains = np.unique(S)
        for d in domains:
            mask = (S == d)
            if mask.sum() < 50: continue
            iso = IsotonicRegression(out_of_bounds='clip')
            iso.fit(raw_probs[mask], y[mask])
            self.calibrators[d] = iso
            
    def _get_raw_ensemble_probs(self, X):
        ensemble_probs = np.zeros(len(X))
        for m in self.models:
             if hasattr(m, 'weights_'):
                 p = np.zeros(len(X))
                 for w, est in zip(m.weights_, m.predictors_):
                     try:
                        p += w * est.predict_proba(X)[:, 1]
                     except:
                        # Fallback for mismatched columns in raw sklearn
                        # Align X to estimator? Est has feature_names_in_
                        # Assume X is aligned by caller for speed, or handle:
                        est_cols = est.feature_names_in_
                        X_sub = X[est_cols]
                        p += w * est.predict_proba(X_sub)[:, 1]
             else:
                 p = m.predict_proba(X)[:, 1]
             ensemble_probs += p
        return ensemble_probs / len(self.models)

    def predict_proba(self, X, source_ids):
        """
        Returns calibrated probabilities.
        """
        raw = self._get_raw_ensemble_probs(X)
        source_ids = np.array(source_ids) # Ensure numpy array for masking
        
        final_probs = np.zeros(len(X))
        # Vectorize calibration application? 
        # Isotonic is per-instance transform.
        # Iterate domains
        unique_sources = np.unique(source_ids)
        
        for d in unique_sources:
            mask = (source_ids == d)
            if d in self.calibrators:
                final_probs[mask] = self.calibrators[d].transform(raw[mask])
            else:
                final_probs[mask] = raw[mask]
                
        return final_probs
        
    def predict(self, X, source_ids, sensitive_features):
        """
        Returns binary decisions based on group thresholds.
        sensitive_features: Array of 0/1 (Gender)
        """
        probs = self.predict_proba(X, source_ids)
        preds = np.zeros(len(X), dtype=int)
        
        # Apply thresholds
        if hasattr(sensitive_features, 'values'): sensitive_features = sensitive_features.values
        
        mask0 = (sensitive_features == 0)
        mask1 = (sensitive_features == 1)
        
        preds[mask0] = (probs[mask0] > self.thresholds['Group0']).astype(int)
        preds[mask1] = (probs[mask1] > self.thresholds['Group1']).astype(int)
        
        return preds
