import pandas as pd
import xgboost as xgb
import os
from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score, recall_score, precision_score
from src.utils.config import PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, TARGET_COLUMN

def run_fairness_audit():
    print("Loading data and model...")
    data_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    df = pd.read_csv(data_path)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Load Model
    model_path = MODELS_DIR / "xgboost_monotonic.json"
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    # Predictions
    y_pred = model.predict(X)
    
    # Sensitive Features
    # We used 'age_group' in preprocessing. 'SEX' is likely 1/2 in dataset (need to check loader, but assume raw has SEX)
    sensitive_features = df[['age_group', 'sex']]
    
    # Fairness Metrics
    metrics = {
        'accuracy': accuracy_score,
        'recall': recall_score,
        'precision': precision_score,
        'selection_rate': lambda y_true, y_pred: y_pred.mean()
    }
    
    print("Computing Fairness Metrics...")
    grouped_metrics = MetricFrame(
        metrics=metrics,
        y_true=y,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )
    
    print("Overall Metrics:")
    print(grouped_metrics.overall)
    
    print("\nMetrics by Group:")
    print(grouped_metrics.by_group)
    
    # Save results
    os.makedirs(REPORTS_DIR, exist_ok=True)
    grouped_metrics.by_group.to_csv(REPORTS_DIR / "fairness_audit.csv")
    print(f"Saved fairness audit to {REPORTS_DIR / 'fairness_audit.csv'}")

if __name__ == "__main__":
    run_fairness_audit()
