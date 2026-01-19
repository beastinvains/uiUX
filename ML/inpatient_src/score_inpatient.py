# src/score_inpatient.py
# Inference-only scoring for inpatient data using frozen outpatient artifacts

from pathlib import Path
import pandas as pd
import joblib

# ===============================
# Project root (robust to VS Code / terminal)
# ===============================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ===============================
# Paths
# ===============================
DATA_DIR = PROJECT_ROOT / "data" / "inpatient"
FEATURES_PATH = DATA_DIR / "data_with_features.csv"
OUTPUT_PATH = DATA_DIR / "inpatient_scored.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "fraud_risk_model.joblib"
SCALER_PATH = MODEL_DIR / "feature_scaler.joblib"
FEATURE_LIST_PATH = MODEL_DIR / "feature_columns.txt"

# ===============================
# Load inpatient feature data
# ===============================
print("="*50)
print("SCORING INPATIENT DATA")
print("="*50)

print("\n✓ Loading inpatient features...")
data = pd.read_csv(FEATURES_PATH)
print(f"  Loaded: {data.shape}")

# ===============================
# Load feature order (CRITICAL)
# ===============================
print("\n✓ Loading feature list...")
with open(FEATURE_LIST_PATH, "r") as f:
    FEATURE_COLS = [line.strip() for line in f.readlines()]
print(f"  Features: {FEATURE_COLS}")

# Ensure all required features exist
missing = set(FEATURE_COLS) - set(data.columns)
if missing:
    raise ValueError(f"❌ Missing features in inpatient data: {missing}")

X = data[FEATURE_COLS]
print(f"  Feature matrix: {X.shape}")

# ===============================
# Load scaler + model
# ===============================
print("\n✓ Loading model artifacts...")
scaler = joblib.load(SCALER_PATH)
model = joblib.load(MODEL_PATH)
print("  ✓ Scaler loaded")
print("  ✓ Model loaded")

# ===============================
# Scale (transform ONLY)
# ===============================
print("\n✓ Scaling features...")
X_scaled = scaler.transform(X)
print("  ✓ Features scaled (transform only, no fitting)")

# ===============================
# Predict risk scores
# ===============================
print("\n✓ Generating risk scores...")
risk_prob = model.predict_proba(X_scaled)[:, 1]
data["risk_score"] = (risk_prob * 100).round(2)
print("  ✓ Risk scores computed (0-100 scale)")

# ===============================
# Save scored data
# ===============================
print("\n✓ Saving scored data...")
data.to_csv(OUTPUT_PATH, index=False)
print(f"  ✓ Saved → {OUTPUT_PATH}")

# ===============================
# Sanity statistics
# ===============================
print("\n" + "="*50)
print("RISK SCORE DISTRIBUTION")
print("="*50)

print("\n✓ Summary statistics:")
print(data["risk_score"].describe())

print("\n✓ High-risk concentration:")
for p in [1, 5, 10]:
    cutoff = data["risk_score"].quantile(1 - p / 100)
    count = (data["risk_score"] >= cutoff).sum()
    pct = 100 * count / len(data)
    print(f"  Top {p:2d}% (≥{cutoff:5.2f}) → {count:5d} claims ({pct:.1f}%)")

print("\n" + "="*50)
print("🎉 SCORING COMPLETE!")
print("="*50)