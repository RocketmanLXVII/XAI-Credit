import pandas as pd
import numpy as np
from src.utils.config import PROCESSED_DATA_DIR, TARGET_COLUMN

def load_multi_datasets():
    """
    Simulates a multi-dataset environment.
    Returns a dictionary: { 'dataset_name': df }
    
    1. Taiwan: Real data.
    2. LendingClub (Mock): Perturbed Taiwan data to simulate domain shift.
    """
    print("Loading Taiwan Dataset...")
    try:
        taiwan_df = pd.read_csv(PROCESSED_DATA_DIR / "credit_processed.csv")
    except FileNotFoundError:
        print("Error: Processed Taiwan data not found. Run src/data/loader.py first.")
        return {}

    # Mock LendingClub:
    # 1. Shift distribution of Bill Amounts (US uses higher amounts)
    # 2. Add some noise to features
    # 3. Rename columns slightly to test Harmonizer later (optional, keep same for now for diagnostics)
    
    print("Generating Mock LendingClub Dataset...")
    lc_df = taiwan_df.copy()
    
    # Domain Shift: Multiply financial values by currency conversion/wealth factor
    # Taiwan NTD -> USD rough conversion + higher debt load
    financial_cols = [c for c in lc_df.columns if 'amt' in c.lower()]
    for col in financial_cols:
        lc_df[col] = lc_df[col] * np.random.uniform(0.8, 1.2, size=len(lc_df)) * 0.03 # Scale down numbers
        
    # Correlation Shift: Weaken signal slightly to simulate harder dataset
    # We flip 5% of labels (Noise)
    n_flip = int(0.05 * len(lc_df))
    flip_idx = np.random.choice(lc_df.index, n_flip, replace=False)
    lc_df.loc[flip_idx, TARGET_COLUMN] = 1 - lc_df.loc[flip_idx, TARGET_COLUMN]
    
    return {
        'Taiwan': taiwan_df,
        'LendingClub_Mock': lc_df
    }

if __name__ == "__main__":
    datasets = load_multi_datasets()
    for name, df in datasets.items():
        print(f"Loaded {name}: {df.shape}")
