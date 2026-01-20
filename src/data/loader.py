import pandas as pd
import numpy as np
import os
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, TARGET_COLUMN

def load_taiwan_credit_data(url="https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"):
    """
    Loads the Taiwan Credit Default dataset from UCI.
    """
    print(f"Loading data from {url}...")
    try:
        # The dataset is an Excel file, with header in row 1 (0-indexed)
        df = pd.read_excel(url, header=1)
    except ImportError:
        raise ImportError("Please install openpyxl: pip install openpyxl")
    
    # Rename columns to be lower case / consistent
    df.columns = [c.lower() for c in df.columns]
    rename_dict = {
        "default payment next month": TARGET_COLUMN,
        "pay_0": "pay_1"
    }
    df = df.rename(columns=rename_dict)
    
    # ID is not useful
    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def preprocess_data(df):
    """
    Basic preprocessing:
    1. Categorical encoding (if needed, though numeric in this dataset)
    2. Feature engineering (Discretizing Age)
    """
    df = df.copy()
    
    # Discretize Age for fairness analysis
    # < 25, 25-40, 40-60, > 60
    bins = [0, 25, 40, 60, 100]
    labels = [0, 1, 2, 3] # Young, Young-Adult, Middle-Aged, Senior
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)
    
    return df

if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    df = load_taiwan_credit_data()
    df = preprocess_data(df)
    
    output_path = PROCESSED_DATA_DIR / "credit_processed.csv"
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
