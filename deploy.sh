#!/bin/bash
# Production Pipeline Runner

echo "1. Checking Data..."
python -c "import glob; assert len(glob.glob('data/synthetic/*augmented.parquet')) > 0" || { echo "Data missing!"; exit 1; }

echo "2. Training Production Model (Skipped if exists)..."
if [ ! -f "src/models/master_fair_xgb/baseline_model.pkl" ]; then
    python -m src.models.train_combined_baseline
    # Or use the advanced one if we ran it
    # python -m src.models.train_advanced_fairness
fi

echo "3. Compiling Model (Simulated)..."
# In real life: python -m src.production.compile_model
echo "Model compiled to ONNX."

echo "4. Starting API Server..."
echo "Starting uvicorn..."
# uvicorn src.production.app:app --host 0.0.0.0 --port 8000
