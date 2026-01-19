import pandas as pd
import numpy as np
from pathlib import Path

# Paths (ALWAYS use these)
DATA_DIR = Path("data/outpatient")
FEATURES_PATH = DATA_DIR / "data_with_features.csv"
TIME_FEATURES_PATH = DATA_DIR / "data_with_time_features.csv"
MANIFEST_PATH = Path("feature_manifest.txt")

print("="*50)
print("PHASE 8: TIME-WINDOW FEATURES")
print("="*50)

# ========================================
# STEP 1: LOAD DATA WITH DATES
# ========================================
print("\n" + "="*50)
print("STEP 1: LOAD DATA")
print("="*50)

# Load the feature-engineered data
data = pd.read_csv(FEATURES_PATH)

print(f"\n✓ Loaded {len(data)} claims")
print(f"✓ Columns: {len(data.columns)}")

# Convert date to datetime (CRITICAL for time features)
print(f"\n✓ Converting dates to datetime format...")
data["CLM_FROM_DT"] = pd.to_datetime(data["CLM_FROM_DT"])

# Sort by PATIENT + DATE (CRITICAL for patient-level time windows)
# This ensures claims are chronological WITHIN each patient
print(f"✓ Sorting by patient + claim date...")
data = data.sort_values(["DESYNPUF_ID", "CLM_FROM_DT"]).reset_index(drop=True)

print(f"  (This groups each patient's claims chronologically)")

# Check date range
min_date = data["CLM_FROM_DT"].min()
max_date = data["CLM_FROM_DT"].max()
date_span = (max_date - min_date).days

print(f"\n✓ Date range:")
print(f"  Earliest claim: {min_date.date()}")
print(f"  Latest claim: {max_date.date()}")
print(f"  Total span: {date_span} days ({date_span/365:.1f} years)")

# Show sample (now grouped by patient)
print(f"\n✓ Sample data (sorted by patient + date):")
sample = data[["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT"]].head(15)
print(sample)

# Verify sorting worked — show one patient's timeline
print(f"\n✓ Verification: One patient's claim timeline:")
first_patient = data["DESYNPUF_ID"].iloc[0]
patient_claims = data[data["DESYNPUF_ID"] == first_patient].head(10)
print(patient_claims[["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT"]])

print("\n✓ Step 1 complete!")
print("✓ Data is now ready for patient-level time windows")

# ========================================
# STEP 2: PATIENT CLAIM VELOCITY (30 & 90 DAYS)
# ========================================
print("\n" + "="*50)
print("STEP 2: PATIENT CLAIM VELOCITY")
print("="*50)

print("\n✓ Computing claims in last 30 and 90 days for each patient...")
print("  (This detects burst and sustained patterns)")

# 🔧 SAFETY: Check for nulls
null_count = data["CLM_PMT_AMT"].isnull().sum()
print(f"✓ Checking for nulls in CLM_PMT_AMT: {null_count} found")

if null_count > 0:
    print(f"  ⚠️ Filling {null_count} null values with 0")
    data["CLM_PMT_AMT"] = data["CLM_PMT_AMT"].fillna(0)

# Set date as index for rolling
print("✓ Setting date as index for rolling calculation...")
data = data.set_index("CLM_FROM_DT")

# 30-day rolling window
print("✓ Computing 30-day rolling window per patient...")
data["claims_last_30d"] = (
    data.groupby("DESYNPUF_ID")["CLM_PMT_AMT"]
    .rolling(window='30D', closed='left')
    .count()
    .droplevel(0)
)

# 90-day rolling window
print("✓ Computing 90-day rolling window per patient...")
data["claims_last_90d"] = (
    data.groupby("DESYNPUF_ID")["CLM_PMT_AMT"]
    .rolling(window='90D', closed='left')
    .count()
    .droplevel(0)
)

# Reset index
print("✓ Resetting index...")
data = data.reset_index()

# Handle NaN and cast to integer
data["claims_last_30d"] = data["claims_last_30d"].fillna(0).astype(int)
data["claims_last_90d"] = data["claims_last_90d"].fillna(0).astype(int)

print("✓ Features created: claims_last_30d, claims_last_90d (integers)")

# Statistics for 30-day
print(f"\n✓ 30-Day Velocity Statistics:")
print(f"  Mean: {data['claims_last_30d'].mean():.2f} claims")
print(f"  Median: {data['claims_last_30d'].median():.0f} claims")
print(f"  Max: {data['claims_last_30d'].max()} claims")
print(f"  90th percentile: {data['claims_last_30d'].quantile(0.90):.0f} claims")

# Statistics for 90-day
print(f"\n✓ 90-Day Velocity Statistics:")
print(f"  Mean: {data['claims_last_90d'].mean():.2f} claims")
print(f"  Median: {data['claims_last_90d'].median():.0f} claims")
print(f"  Max: {data['claims_last_90d'].max()} claims")
print(f"  90th percentile: {data['claims_last_90d'].quantile(0.90):.0f} claims")

# High-velocity analysis
high_velocity_30d = data[data["claims_last_30d"] >= 5]
high_velocity_90d = data[data["claims_last_90d"] >= 8]

print(f"\n✓ High-velocity claims:")
print(f"  30-day (≥5 claims): {len(high_velocity_30d)} ({100*len(high_velocity_30d)/len(data):.2f}%)")
print(f"  90-day (≥8 claims): {len(high_velocity_90d)} ({100*len(high_velocity_90d)/len(data):.2f}%)")

# Show sample with both windows
print(f"\n✓ Sample claims with both velocity windows:")
sample = data[["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT",  "claims_last_30d", "claims_last_90d"]].head(20)
print(sample)

# Show example of sustained high-velocity patient (90-day)
if len(high_velocity_90d) > 0:
    print(f"\n✓ Example sustained high-velocity patient (90-day ≥8):")
    pid = data.loc[data["claims_last_90d"] >= 8, "DESYNPUF_ID"].iloc[0]
    patient_history = data[data["DESYNPUF_ID"] == pid].head(15)
    print(patient_history[["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT", "claims_last_30d", "claims_last_90d"]])

print("\n✓ Step 2 complete!")


# ========================================
# STEP 3: AMOUNT ACCELERATION (30 & 90 DAYS)
# ========================================
print("\n" + "="*50)
print("STEP 3: AMOUNT ACCELERATION")
print("="*50)

print("\n✓ Computing average claim amounts in last 30 and 90 days...")
print("  (This detects cost escalation)")

# Set date as index for rolling
data = data.set_index("CLM_FROM_DT")

# 30-day rolling average (CRITICAL: closed='left' to exclude current claim)
print("✓ Computing 30-day rolling average...")
data["amt_avg_last_30d"] = (
    data.groupby("DESYNPUF_ID")["CLM_PMT_AMT"]
    .rolling(window='30D', closed='left')  # 🔧 FIX: Exclude current claim
    .mean()
    .droplevel(0)
)

# 90-day rolling average (CRITICAL: closed='left' to exclude current claim)
print("✓ Computing 90-day rolling average...")
data["amt_avg_last_90d"] = (
    data.groupby("DESYNPUF_ID")["CLM_PMT_AMT"]
    .rolling(window='90D', closed='left')  # 🔧 FIX: Exclude current claim
    .mean()
    .droplevel(0)
)

# Reset index
data = data.reset_index()

# Handle NaN
data["amt_avg_last_30d"] = data["amt_avg_last_30d"].fillna(0)
data["amt_avg_last_90d"] = data["amt_avg_last_90d"].fillna(0)

print("✓ Features created: amt_avg_last_30d, amt_avg_last_90d")

# Calculate acceleration ratios
print("✓ Computing acceleration ratios...")
print("  Note: Baseline (avg_amt_per_patient) is computed over full history")
print("  This is a normalization reference, not a strictly causal signal")

# 30-day acceleration
data["amt_accel_30d"] = data["amt_avg_last_30d"] / data["avg_amt_per_patient"]
data["amt_accel_30d"] = data["amt_accel_30d"].replace([np.inf, -np.inf], 0).fillna(0)
data["amt_accel_30d"] = data["amt_accel_30d"].clip(upper=10)

# 90-day acceleration
data["amt_accel_90d"] = data["amt_avg_last_90d"] / data["avg_amt_per_patient"]
data["amt_accel_90d"] = data["amt_accel_90d"].replace([np.inf, -np.inf], 0).fillna(0)
data["amt_accel_90d"] = data["amt_accel_90d"].clip(upper=10)

print("✓ Features created: amt_accel_30d, amt_accel_90d (ratios)")

# Statistics
print(f"\n✓ 30-Day Acceleration Statistics:")
print(f"  Mean recent avg: ${data['amt_avg_last_30d'].mean():.2f}")
print(f"  Mean acceleration: {data['amt_accel_30d'].mean():.2f}x")
print(f"  Max acceleration: {data['amt_accel_30d'].max():.2f}x")

print(f"\n✓ 90-Day Acceleration Statistics:")
print(f"  Mean recent avg: ${data['amt_avg_last_90d'].mean():.2f}")
print(f"  Mean acceleration: {data['amt_accel_90d'].mean():.2f}x")
print(f"  Max acceleration: {data['amt_accel_90d'].max():.2f}x")

# Find accelerating claims
accel_30d = data[data["amt_accel_30d"] >= 2.0]
accel_90d = data[data["amt_accel_90d"] >= 2.0]

print(f"\n✓ Accelerating claims (≥2x baseline):")
print(f"  30-day: {len(accel_30d)} ({100*len(accel_30d)/len(data):.2f}%)")
print(f"  90-day: {len(accel_90d)} ({100*len(accel_90d)/len(data):.2f}%)")

# Show sample
print(f"\n✓ Sample claims with acceleration:")
sample = data[["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT", 
               "avg_amt_per_patient", "amt_avg_last_30d", "amt_accel_30d",
               "amt_avg_last_90d", "amt_accel_90d"]].head(20)
print(sample)

# Show high-acceleration example
if len(accel_90d) > 0:
    print(f"\n✓ Example sustained acceleration (90-day ≥2x):")
    pid = data.loc[data["amt_accel_90d"] >= 2.0, "DESYNPUF_ID"].iloc[0]
    patient_history = data[data["DESYNPUF_ID"] == pid].head(15)
    print(patient_history[["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT",
                          "avg_amt_per_patient", "amt_avg_last_30d", "amt_accel_30d",
                          "amt_avg_last_90d", "amt_accel_90d"]])

print("\n✓ Step 3 complete!")


# ========================================
# STEP 4: PROVIDER RISK SURGE (90 DAYS)
# ========================================
print("\n" + "="*50)
print("STEP 4: PROVIDER RISK SURGE")
print("="*50)

print("\n✓ Computing provider risk behavior in last 90 days...")
print("  (This detects emerging provider-level fraud)")

# 🔧 SAFETY: Assert is_extreme_claim exists
assert "is_extreme_claim" in data.columns, "is_extreme_claim must exist from feature engineering"
print("✓ Verified: is_extreme_claim column exists")

# Sort by provider + date (required for groupby().rolling())
print("✓ Sorting by provider + date (required for grouped rolling)...")
data = data.sort_values(["AT_PHYSN_NPI", "CLM_FROM_DT"]).reset_index(drop=True)

# Set date as index
print("✓ Setting date as index...")
data = data.set_index("CLM_FROM_DT")

# Total claims per provider (90d)
print("✓ Computing provider's total claims in last 90 days...")
data["provider_claims_last_90d"] = (
    data.groupby("AT_PHYSN_NPI")["CLM_ID"]
    .rolling("90D", closed="left")
    .count()
    .reset_index(level=0, drop=True)
    .fillna(0)
    .astype(int)
)

# Extreme claims per provider (90d)
# Using .sum() on binary flag is cleaner than filtering + counting
print("✓ Computing provider's extreme claims in last 90 days...")
data["provider_extreme_last_90d"] = (
    data["is_extreme_claim"]
    .groupby(data["AT_PHYSN_NPI"])
    .rolling("90D", closed="left")
    .sum()
    .reset_index(level=0, drop=True)
    .fillna(0)
    .astype(int)
)

# Reset index
print("✓ Resetting index...")
data = data.reset_index()

# Compute surge ratio
print("✓ Computing risk surge ratio...")
data["provider_risk_surge_90d"] = (
    data["provider_extreme_last_90d"] / data["provider_claims_last_90d"]
).replace([np.inf, -np.inf], 0).fillna(0)

# Neutralize low-volume providers (< 5 recent claims)
print("✓ Neutralizing low-volume providers (<5 recent claims)...")
data.loc[data["provider_claims_last_90d"] < 5, "provider_risk_surge_90d"] = 0

print("✓ Feature created: provider_risk_surge_90d (ratio)")

# Re-sort back to patient + date for consistency
print("✓ Re-sorting back to patient + date order...")
data = data.sort_values(["DESYNPUF_ID", "CLM_FROM_DT"]).reset_index(drop=True)

# Statistics
print(f"\n✓ Provider Risk Surge Statistics:")
print(f"  Mean surge: {data['provider_risk_surge_90d'].mean():.2%}")
print(f"  Median surge: {data['provider_risk_surge_90d'].median():.2%}")
print(f"  Max surge: {data['provider_risk_surge_90d'].max():.2%}")

# Find surging providers
surging = data[data["provider_risk_surge_90d"] >= 0.30]
high_surge = data[data["provider_risk_surge_90d"] >= 0.50]

print(f"\n✓ Claims from surging providers:")
print(f"  Moderate surge (≥30%): {len(surging)} ({100*len(surging)/len(data):.2f}%)")
print(f"  High surge (≥50%): {len(high_surge)} ({100*len(high_surge)/len(data):.2f}%)")

# Compare with historical intensity
print(f"\n✓ Comparison: Historical vs Recent Risk:")
historical_mean = data["provider_risk_intensity"].mean()
surge_mean = data["provider_risk_surge_90d"].mean()
print(f"  Historical (all-time): {historical_mean:.2%}")
print(f"  Recent surge (90d): {surge_mean:.2%}")

# Show sample
print(f"\n✓ Sample claims with provider surge:")
sample = data[["DESYNPUF_ID", "CLM_FROM_DT", "AT_PHYSN_NPI", "CLM_PMT_AMT",
               "provider_risk_intensity", "provider_claims_last_90d", 
               "provider_extreme_last_90d", "provider_risk_surge_90d"]].head(20)
print(sample)

# Show high-surge example
if len(high_surge) > 0:
    print(f"\n✓ Example high-surge provider (≥50% recent extreme):")
    surge_provider = high_surge.iloc[0]["AT_PHYSN_NPI"]
    provider_history = data[data["AT_PHYSN_NPI"] == surge_provider].head(15)
    print(provider_history[["AT_PHYSN_NPI", "CLM_FROM_DT", "CLM_PMT_AMT",
                           "amt_percentile", "provider_risk_intensity",
                           "provider_claims_last_90d", "provider_extreme_last_90d",
                           "provider_risk_surge_90d"]])

print("\n✓ Step 4 complete!")



# ====# ========================================
# STEP 5: SAVE ENRICHED DATASET
# ========================================
print("\n" + "="*50)
print("STEP 5: SAVE ENRICHED DATASET")
print("="*50)

# Define expected time features
expected_time_features = [
    "claims_last_30d", 
    "claims_last_90d",
    "amt_avg_last_30d", 
    "amt_accel_30d",
    "amt_avg_last_90d", 
    "amt_accel_90d",
    "provider_claims_last_90d", 
    "provider_extreme_last_90d", 
    "provider_risk_surge_90d"
]

# Verify all features exist
print("\n✓ Verifying time-window features...")
missing_features = [f for f in expected_time_features if f not in data.columns]

if missing_features:
    print(f"  ⚠️ WARNING: Missing features: {missing_features}")
else:
    print(f"  ✓ All {len(expected_time_features)} time features present")

# List features that were actually created
actual_time_features = [f for f in expected_time_features if f in data.columns]

print(f"\n✓ Time-window features created: {len(actual_time_features)}")
for i, feat in enumerate(actual_time_features, 1):
    print(f"  {i}. {feat}")

# Show summary statistics
print(f"\n✓ Feature Summary:")
summary_features = [
    "claims_last_30d", 
    "claims_last_90d", 
    "amt_accel_30d", 
    "amt_accel_90d", 
    "provider_risk_surge_90d"
]
for feat in summary_features:
    if feat in data.columns:
        non_zero = (data[feat] > 0).sum()
        print(f"  {feat:30s} non-zero: {non_zero:,} ({100*non_zero/len(data):.1f}%)")

# Save enriched dataset with float precision control
print(f"\n✓ Saving enriched dataset to '{TIME_FEATURES_PATH}'...")
data.to_csv(TIME_FEATURES_PATH, index=False, float_format="%.5f")

print(f"  ✓ Saved successfully with 5-decimal precision!")
print(f"  Total claims: {len(data):,}")
print(f"  Total columns: {len(data.columns)}")

# Save feature manifest (reproducibility)
print(f"\n✓ Saving feature manifest...")
with open(MANIFEST_PATH, "w") as f:
    f.write("="*50 + "\n")
    f.write("FEATURE MANIFEST\n")
    f.write(f"Generated: {pd.Timestamp.now()}\n")
    f.write(f"Total features: {len(data.columns)}\n")
    f.write(f"Total claims: {len(data):,}\n")
    f.write("="*50 + "\n\n")
    
    f.write("CORE FEATURES (Phase 6):\n")
    core_features = [
        "DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT", "AT_PHYSN_NPI", "CLM_ID",
        "claims_per_patient", "avg_amt_per_patient", "amt_deviation_ratio",
        "amt_percentile", "is_extreme_claim", "provider_risk_intensity"
    ]
    for feat in core_features:
        if feat in data.columns:
            f.write(f"  - {feat}\n")
    
    f.write("\nTIME-WINDOW FEATURES (Phase 8):\n")
    for feat in actual_time_features:
        f.write(f"  - {feat}\n")
    
    f.write("\nALL COLUMNS (alphabetical):\n")
    for col in sorted(data.columns):
        f.write(f"  - {col}\n")

print(f"  ✓ Feature manifest saved to '{MANIFEST_PATH}'")

print("\n" + "="*50)
print("🎉 PHASE 8 COMPLETE!")
print("="*50)

print("\n✓ Summary:")
print(f"  Original features (Phase 6): 5")
print(f"  Time-window features (Phase 8): {len(actual_time_features)}")
print(f"  Total features for retraining: {5 + len(actual_time_features)}")
print(f"\n✓ Files created:")
print(f"  - {TIME_FEATURES_PATH}")
print(f"  - {MANIFEST_PATH}")
print(f"\n✓ Dataset ready for model retraining!")