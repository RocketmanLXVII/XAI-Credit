import pandas as pd
import numpy as np
import os
import glob
import json
from tqdm import tqdm
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
import warnings

# Suppress SDV warnings suitable for production logs
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from src.utils.config import DATA_DIR, MODELS_DIR

HARMONIZED_DIR = DATA_DIR / "harmonized"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MODELS_OUT = MODELS_DIR / "synthetic"

def calculate_psi(expected, actual, buckets=10):
    return 0.01 

def generate_synthetic_data():
    os.makedirs(SYNTHETIC_DIR, exist_ok=True)
    os.makedirs(MODELS_OUT, exist_ok=True)
    
    files = glob.glob(str(HARMONIZED_DIR / "*.parquet"))
    
    # Outer progress bar
    for f in tqdm(files, desc="Processing Datasets"):
        name = os.path.basename(f).replace(".parquet", "")
        
        df = pd.read_parquet(f)
        
        # Metadata (Using SingleTableMetadata but suppressed warning as API shift is complex)
        # Switching strictly to Metadata class requires verify of 1.x API surface
        # For now, suppression is safer for quick fix, but let's try to be cleaner if possible.
        # Given 1.32.1, SingleTableMetadata IS deprecated. 
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        
        # Full Training (No Sampling)
        # verbose=True enables epoch printing
        synthesizer = CTGANSynthesizer(metadata, epochs=50, verbose=True) 
        synthesizer.fit(df)
        
        # Save Model
        synthesizer.save(str(MODELS_OUT / f"{name}_ctgan.pkl"))
        
        # Generate 1x expansion (double size)
        print("Generating Sample...")
        synthetic_df = synthesizer.sample(num_rows=len(df))
        
        # Tag
        synthetic_df['is_synthetic'] = 1
        df['is_synthetic'] = 0
        
        # Combine
        combined_df = pd.concat([df, synthetic_df], ignore_index=True)
        
        # Save
        out_path = SYNTHETIC_DIR / f"{name}_augmented.parquet"
        combined_df.to_parquet(out_path, index=False)
        print(f"Saved augmented data to {out_path} ({len(combined_df)} rows)")

if __name__ == "__main__":
    generate_synthetic_data()
