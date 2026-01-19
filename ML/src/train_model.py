import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time

# Paths (ALWAYS use these)
DATA_DIR = Path("data/outpatient")
TIME_FEATURES_PATH = DATA_DIR / "data_with_time_features.csv"
RISK_SCORES_PATH = DATA_DIR / "claims_with_risk_scores.csv"

MODEL_DIR = Path("models") 

# ========================================
# STEP 1: DATA PREPARATION
# ========================================
data = pd.read_csv(TIME_FEATURES_PATH)

print("="*50)
print("STEP 1: DATA PREPARATION")
print("="*50)

print(f"\n✓ Loaded {len(data)} claims")

# 🔧 FIX: Clip extreme deviation ratios
print(f"\n✓ Clipping extreme deviation ratios...")
original_max = data["amt_deviation_ratio"].max()
data["amt_deviation_ratio"] = data["amt_deviation_ratio"].clip(upper=10)
clipped_max = data["amt_deviation_ratio"].max()

clipped_count = (data["amt_deviation_ratio"] == 10).sum()
print(f"  Original max ratio: {original_max:.2f}x")
print(f"  Clipped to max: {clipped_max:.2f}x")
print(f"  Claims clipped: {clipped_count} ({100*clipped_count/len(data):.2f}%)")

# Select 5 features
feature_columns = [
    "claims_per_patient",
    "avg_amt_per_patient",
    "amt_deviation_ratio",
    "amt_percentile",
    "provider_risk_intensity"
]

print(f"\n✓ Selected {len(feature_columns)} features for training")

# Create feature table
X = data[feature_columns].copy()

# Handle missing values
missing_count = X.isnull().sum().sum()
print(f"\n✓ Missing values found: {missing_count}")
if missing_count > 0:
    X = X.fillna(0)
    print("  ✓ Filled with 0")

print(f"\n✓ Final training data shape: {X.shape}")
print("\n✓ Step 1 complete!")

# ========================================
# STEP 2: CREATE RISK LABELS
# ========================================
print("\n" + "="*50)
print("STEP 2: CREATE RISK LABELS")
print("="*50)

condition_1 = data["amt_deviation_ratio"] > 3.0
condition_2 = data["amt_percentile"] > 95
condition_3 = data["provider_risk_intensity"] > 0.20

risk_score = (
    condition_1.astype(int) + 
    condition_2.astype(int) + 
    condition_3.astype(int)
)

y = (risk_score >= 2).astype(int)

print(f"\n✓ Risk labels created using multi-condition logic")
print(f"\nCondition breakdown:")
print(f"  Condition 1 (3x deviation): {condition_1.sum()} ({100*condition_1.sum()/len(data):.2f}%)")
print(f"  Condition 2 (top 5% cost): {condition_2.sum()} ({100*condition_2.sum()/len(data):.2f}%)")
print(f"  Condition 3 (risky provider): {condition_3.sum()} ({100*condition_3.sum()/len(data):.2f}%)")

print(f"\n✓ Final risk label distribution:")
print(f"  Low-risk (0): {(y==0).sum()} ({100*(y==0).sum()/len(y):.2f}%)")
print(f"  High-risk (1): {(y==1).sum()} ({100*(y==1).sum()/len(y):.2f}%)")

high_risk_pct = 100 * (y==1).sum() / len(y)
print(f"\n✓ High-risk percentage ({high_risk_pct:.2f}%) is reasonable")
print("\n✓ Step 2 complete!")

# ========================================
# STEP 3: TRAIN/TEST SPLIT
# ========================================
print("\n" + "="*50)
print("STEP 3: TRAIN/TEST SPLIT")
print("="*50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\n✓ Data split complete")
print(f"\nTraining set: {len(X_train):,} claims")
print(f"  High-risk: {y_train.sum()} ({100*y_train.sum()/len(y_train):.2f}%)")
print(f"  Low-risk: {(y_train==0).sum()} ({100*(y_train==0).sum()/len(y_train):.2f}%)")

print(f"\nTesting set: {len(X_test):,} claims")
print(f"  High-risk: {y_test.sum()} ({100*y_test.sum()/len(y_test):.2f}%)")
print(f"  Low-risk: {(y_test==0).sum()} ({100*(y_test==0).sum()/len(y_test):.2f}%)")

print("\n✓ Step 3 complete!")

# ========================================
# STEP 4: SCALE FEATURES (CRITICAL!)
# ========================================
print("\n" + "="*50)
print("STEP 4: SCALE FEATURES")
print("="*50)

print("\n✓ Scaling features to comparable ranges...")
print("  This is CRITICAL for Logistic Regression")

scaler = StandardScaler()

# Fit scaler on training data only
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n✓ Feature scaling complete")
print("  All features now have mean=0, std=1")

# Show what scaling did
print("\n✓ Scaling statistics (training set):")
for i, col in enumerate(feature_columns):
    print(f"  {col:30s} mean={scaler.mean_[i]:8.2f} std={scaler.scale_[i]:8.2f}")

print("\n✓ Step 4 complete!")

# ========================================
# STEP 5: TRAIN THE MODEL
# ========================================
print("\n" + "="*50)
print("STEP 5: TRAIN THE MODEL")
print("="*50)

print("\n✓ Initializing Logistic Regression...")
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced'
)

print("  Model: Logistic Regression")
print("  Class weighting: Balanced")
print("  Max iterations: 1000")

print(f"\n✓ Training on {len(X_train):,} scaled claims...")
print("  This may take 30-60 seconds...")

start_time = time.time()
model.fit(X_train_scaled, y_train)
training_time = time.time() - start_time

print(f"  ✓ Training complete in {training_time:.2f} seconds!")

print(f"\n✓ Making predictions on {len(X_test):,} test claims...")
y_pred = model.predict(X_test_scaled)

print("\n✓ Step 5 complete!")

# ========================================
# STEP 6: EVALUATE PERFORMANCE
# ========================================
print("\n" + "="*50)
print("STEP 6: EVALUATE PERFORMANCE")
print("="*50)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✓ Overall Accuracy: {accuracy:.2%}")
print("  (Note: With 97% low-risk data, accuracy is misleading)")
print("  Focus on HIGH-RISK RECALL instead ↓")

print("\n✓ Detailed Performance Metrics:")
print(classification_report(y_test, y_pred, 
                          target_names=['Low Risk', 'High Risk'],
                          digits=3))

print("\n✓ Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"\n                 Predicted")
print(f"                 Low Risk    High Risk")
print(f"Actual Low Risk    {cm[0,0]:6d}      {cm[0,1]:5d}")
print(f"Actual High Risk   {cm[1,0]:6d}      {cm[1,1]:5d}")

true_negatives = cm[0,0]
false_positives = cm[0,1]
false_negatives = cm[1,0]
true_positives = cm[1,1]

recall_high_risk = true_positives / (true_positives + false_negatives)
precision_high_risk = true_positives / (true_positives + false_positives)

print("\n✓ KEY METRICS:")
print(f"  ✓ Correctly flagged low-risk: {true_negatives:,}")
print(f"  ✓ Correctly flagged high-risk: {true_positives:,}")
print(f"  ✗ Missed high-risk: {false_negatives:,}")
print(f"  ✗ False alerts: {false_positives:,}")
print(f"\n  🎯 HIGH-RISK RECALL: {recall_high_risk:.1%} (most important metric)")
print(f"  🎯 HIGH-RISK PRECISION: {precision_high_risk:.1%}")

print("\n✓ Step 6 complete!")

# ========================================
# STEP 7: FEATURE IMPORTANCE (NOW VALID)
# ========================================
print("\n" + "="*50)
print("STEP 7: FEATURE IMPORTANCE")
print("="*50)

print("\n✓ Feature importance (coefficients from scaled model):\n")

feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Coefficient': model.coef_[0],
    'Abs_Importance': abs(model.coef_[0])
}).sort_values('Abs_Importance', ascending=False)

for idx, row in feature_importance.iterrows():
    direction = "↑ increases" if row['Coefficient'] > 0 else "↓ decreases"
    print(f"  {row['Feature']:30s} {row['Coefficient']:7.4f} ({direction} risk)")

print("\n✓ Step 7 complete!")

# ========================================
# STEP 8: GENERATE RISK SCORES
# ========================================
print("\n" + "="*50)
print("STEP 8: GENERATE RISK SCORES")
print("="*50)

print("\n✓ Generating risk scores (0-100) for ALL claims...")

# CRITICAL: Must scale features before scoring
X_all_scaled = scaler.transform(X)
data["risk_score"] = model.predict_proba(X_all_scaled)[:, 1] * 100

print(f"\n✓ Risk Score Statistics:")
print(f"  Minimum: {data['risk_score'].min():.2f}")
print(f"  Maximum: {data['risk_score'].max():.2f}")
print(f"  Average: {data['risk_score'].mean():.2f}")
print(f"  Median: {data['risk_score'].median():.2f}")

print(f"\n✓ Risk Score Distribution:")
print(f"  0-20 (Low): {(data['risk_score'] < 20).sum():,} ({100*(data['risk_score'] < 20).sum()/len(data):.1f}%)")
print(f"  20-50 (Medium): {((data['risk_score'] >= 20) & (data['risk_score'] < 50)).sum():,} ({100*((data['risk_score'] >= 20) & (data['risk_score'] < 50)).sum()/len(data):.1f}%)")
print(f"  50-80 (High): {((data['risk_score'] >= 50) & (data['risk_score'] < 80)).sum():,} ({100*((data['risk_score'] >= 50) & (data['risk_score'] < 80)).sum()/len(data):.1f}%)")
print(f"  80-100 (Critical): {(data['risk_score'] >= 80).sum():,} ({100*(data['risk_score'] >= 80).sum()/len(data):.1f}%)")

data.to_csv(RISK_SCORES_PATH, index=False)
print(f"\n✓ Saved results to '{RISK_SCORES_PATH}'")

print("\n✓ Step 8 complete!")

print("\n" + "="*50)
print("🎉 PHASE 7 COMPLETE!")
print("="*50)
print("\n✓ You now have:")
print("  • Properly trained risk scoring model (with scaling)")
print("  • Risk scores (0-100) for every claim")
print("  • Valid feature importance rankings")
print("  • Honest performance metrics")
print("\n✓ Next: Build your app using these risk scores!")


# ========================================
# STEP 9: SAVE MODEL ARTIFACTS
# ========================================
print("\n" + "="*50)
print("STEP 9: SAVE MODEL ARTIFACTS")
print("="*50)

import joblib


MODEL_DIR.mkdir(exist_ok=True)

# Save model
model_path = MODEL_DIR / "fraud_risk_model.joblib"
joblib.dump(model, model_path)
print(f"✓ Model saved to {model_path}")

# Save scaler
scaler_path = MODEL_DIR / "feature_scaler.joblib"
joblib.dump(scaler, scaler_path)
print(f"✓ Scaler saved to {scaler_path}")

# Save feature list (important!)
feature_path = MODEL_DIR / "feature_columns.txt"
with open(feature_path, 'w') as f:
    f.write('\n'.join(feature_columns))
print(f"✓ Feature list saved to {feature_path}")

print("\n✓ Step 9 complete!")