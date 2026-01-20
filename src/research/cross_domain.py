import pandas as pd
import xgboost as xgb
import os
from sklearn.metrics import roc_auc_score, accuracy_score
from src.data.mock_loader import load_multi_datasets
from src.utils.config import REPORTS_DIR, RANDOM_STATE, TARGET_COLUMN

def run_cross_domain():
    print("Loading Multi-Datasets...")
    datasets = load_multi_datasets()
    names = list(datasets.keys())
    
    results = []
    
    # Pairwise evaluation
    for train_name in names:
        print(f"\nTraining on {train_name}...")
        df_train = datasets[train_name]
        X_train = df_train.drop(columns=[TARGET_COLUMN])
        y_train = df_train[TARGET_COLUMN]
        
        # Train Unconstrained Model
        model = xgb.XGBClassifier(
            n_estimators=100, 
            max_depth=4, 
            learning_rate=0.1,
            random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        
        for test_name in names:
            if train_name == test_name:
                # Same Domain (Self-Test) - usually we'd split but seeing 'train performance' vs 'transfer' is interesting
                # Or better, just split the train set for self-eval
                # For this script, let's just do Train (Full) -> Test (Full) for cross, and ignore self-overfit
                continue
                
            print(f"  Testing on {test_name}...")
            df_test = datasets[test_name]
            X_test = df_test.drop(columns=[TARGET_COLUMN])
            y_test = df_test[TARGET_COLUMN]
            
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
            
            results.append({
                'Train_Domain': train_name,
                'Test_Domain': test_name,
                'AUC': auc
            })
            print(f"  -> AUC: {auc:.4f}")

    # Save
    out_dir = REPORTS_DIR / "diagnostic"
    os.makedirs(out_dir, exist_ok=True)
    res_df = pd.DataFrame(results)
    res_df.to_csv(out_dir / "cross_domain_matrix.csv", index=False)
    print(f"\nSaved cross-domain matrix to {out_dir / 'cross_domain_matrix.csv'}")

if __name__ == "__main__":
    run_cross_domain()
