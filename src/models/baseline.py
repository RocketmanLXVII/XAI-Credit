import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import os
from src.utils.config import PROCESSED_DATA_DIR, MODELS_DIR, TARGET_COLUMN, RANDOM_STATE

def train_baseline_model():
    print("Loading processed data...")
    data_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found at {data_path}. Run src.data.loader first.")
        
    df = pd.read_csv(data_path)
    
    # Simple feature selection for baseline (drop non-numeric for now if any remaining, and target)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Train test split
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Logistic Regression
    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    
    # Evaluation
    train_preds = model.predict_proba(X_train_scaled)[:, 1]
    test_preds = model.predict_proba(X_test_scaled)[:, 1]
    
    train_auc = roc_auc_score(y_train, train_preds)
    test_auc = roc_auc_score(y_test, test_preds)
    
    print(f"Values: Train AUC: {train_auc:.4f}, Test AUC: {test_auc:.4f}")
    
    # Save artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "baseline_logreg.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    print(f"Model saved to {MODELS_DIR / 'baseline_logreg.pkl'}")
    
    return model, test_auc

if __name__ == "__main__":
    train_baseline_model()
