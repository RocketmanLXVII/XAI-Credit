from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "src" / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Dataset constants (Taiwan Credit Default)
TARGET_COLUMN = "default"
PROTECTED_ATTRIBUTES = ["SEX", "AGE_GROUP"]
SENSITIVE_FEATURES = ["SEX", "MARRIAGE", "AGE"]

# Random Seed
RANDOM_STATE = 42
