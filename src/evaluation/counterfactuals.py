import pandas as pd
import dice_ml
import xgboost as xgb
import joblib
import os
import numpy as np
from src.utils.config import PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, TARGET_COLUMN

def run_counterfactuals():
    print("Loading data and model...")
    data_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    df = pd.read_csv(data_path)
    
    model_path = MODELS_DIR / "xgboost_monotonic.json"
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    # 1. Define Features
    # Actionable features: Bills, Payments
    # Immutable features: Age, Sex, Marital Status, Education (hard to change quickly)
    
    # Get range for permitted_range logic
    # Example: Bill amount shouldn't be negative (unless credit), Pay amount > 0
    
    # Let's inspect columns to automate somewhat
    feature_names = df.drop(columns=[TARGET_COLUMN]).columns.tolist()
    
    mutable_features = []
    permitted_range = {}
    
    for col in feature_names:
        if 'pay_amt' in col:
            mutable_features.append(col)
            # Payment must be positive, max reasonable (e.g. 2x max observed or just huge)
            permitted_range[col] = [0, df[col].max() * 2]
        elif 'bill_amt' in col:
            mutable_features.append(col)
            # Bills can be negative (credit), but usually bounded by limit
            # Let's just bound by data range extended
            permitted_range[col] = [df[col].min(), df[col].max()]
        elif 'pay_' in col and 'amt' not in col: # Repayment status
             # In reality, you can't "change" past history, but you can "wait" for it to improve.
             # Ideally we restrict this, but for DiCE demo we allow it to improve (lower is better)
             # However, changing 'pay_0' (Sep) implies changing behavior now.
             mutable_features.append(col)
             permitted_range[col] = [-2, 8] # Code range
    
    # Immutable
    # age_group, sex, marriage, education, etc.
    # Note: DiCE 'features_to_vary' acts as the whitelist of mutable features
    
    print(f"Mutable Features selected: {mutable_features}")
    
    # DiCE Data
    d = dice_ml.Data(dataframe=df, continuous_features=feature_names, outcome_name=TARGET_COLUMN)
    
    # DiCE Model
    m = dice_ml.Model(model=model, backend="sklearn")
    
    # DiCE Explainer
    exp = dice_ml.Dice(d, m, method="random")
    
    # Find a rejected applicant
    preds = model.predict(df.drop(columns=[TARGET_COLUMN]))
    bad_indices = [i for i, x in enumerate(preds) if x == 1]
    
    if bad_indices:
        query_idx = bad_indices[0]
        query_instance = df.iloc[query_idx:query_idx+1].drop(columns=[TARGET_COLUMN])
        print(f"Generating ROBUST counterfactuals for instance {query_idx}...")
        
        # Validation Check: Ensure we don't accidentally ask to change Age
        
        dice_exp = exp.generate_counterfactuals(
            query_instance, 
            total_CFs=3, 
            desired_class=0,
            features_to_vary=mutable_features, # Strict Constraint: Only touch financial levers
            permitted_range=permitted_range    # Strict Constraint: Realistic bounds
        )
        
        # Visualize
        dice_exp.visualize_as_dataframe(show_only_changes=True)
        
        # Save
        os.makedirs(REPORTS_DIR, exist_ok=True)
        cf_df = dice_exp.cf_examples_list[0].final_cfs_df
        cf_df.to_csv(REPORTS_DIR / "counterfactuals_robust.csv")
        print(f"Saved Robust Counterfactuals to {REPORTS_DIR / 'counterfactuals_robust.csv'}")
        
    else:
        print("No default predictions found.")

if __name__ == "__main__":
    run_counterfactuals()
