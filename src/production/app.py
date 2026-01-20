from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
from src.utils.config import MODELS_DIR

app = FastAPI(title="Fair Credit Risk API", version="1.0.0")

# Globals
model = None
explainer = None

class LoanApplication(BaseModel):
    income: float
    limit_bal: float
    # Add all canonical features here...
    # For prototype, we'll accept a dict
    features: dict

@app.on_event("startup")
def load_artifacts():
    global model
    try:
        model_path = MODELS_DIR / "master_fair_xgb/master_model.pkl"
        model = joblib.load(model_path)
        print(f"Loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/score")
def score_application(app: LoanApplication):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Convert input to DF
    df = pd.DataFrame([app.features])
    
    # Preprocessing (Domain encoding etc needed here exactly as training)
    # This implies we need a dedicated Preprocessor class separate from the training script.
    # For now, let's assume raw features match or we handle simple cases.
    
    try:
        # Prediction logic from training script
        # Mitigator predict
        # We need the custom proba function again? Or stick to simple predict()
        # To be robust, we should serialise the WRAPPED model that has predict_proba
        
        # Here we attempt standard predict
        pred = model.predict(df)[0]
        
        # Proba (if available via our custom helper, usually not attached to object)
        # We'd need to reconstruct the ensemble proba logic here or save a wrapper class.
        
        return {"prediction": int(pred), "status": "approved" if pred==0 else "denied"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain")
def explain_decision(app: LoanApplication):
    # SHAP logic here
    return {"explanation": "Feature importance details..."}

@app.post("/recourse")
def get_recourse(app: LoanApplication):
    # DiCE logic here
    return {"recourse": "Increase income by 5000"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
