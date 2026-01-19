import pandas as pd
from pathlib import Path


DATA_DIR = Path("data/outpatient")
CLEANED_PATH = DATA_DIR / "cleaned_claims_data.csv"
FEATURES_PATH = DATA_DIR / "data_with_features.csv"


# Load cleaned data
data = pd.read_csv(CLEANED_PATH)

# Convert date back to datetime (CSV saves it as string)
data["CLM_FROM_DT"] = pd.to_datetime(data["CLM_FROM_DT"])

print(f"Loaded {len(data)} cleaned claims")
print(f"Date range: {data['CLM_FROM_DT'].min()} to {data['CLM_FROM_DT'].max()}")
print(f"Unique patients: {data['DESYNPUF_ID'].nunique()}\n")

# ========================================
# FEATURE 1: Claims per patient
# ========================================


print("Creating Feature 1: claims_per_patient...")

data["claims_per_patient"] = data.groupby("DESYNPUF_ID")["CLM_ID"].transform("count")

print("✓ Feature created!")
print(f"\nStatistics:")
print(f"  Average claims per patient: {data['claims_per_patient'].mean():.1f}")
print(f"  Minimum: {data['claims_per_patient'].min()}")
print(f"  Maximum: {data['claims_per_patient'].max()}")
print(f"  Median: {data['claims_per_patient'].median():.0f}")

# Show some examples
print("\nSample patients:")
print(data[["DESYNPUF_ID", "CLM_PMT_AMT", "claims_per_patient"]].head(10))

# ========================================
# FEATURE 2: Average amount per patient
# ========================================
print("Creating Feature 2: avg_amt_per_patient...")

data["avg_amt_per_patient"] = data.groupby("DESYNPUF_ID")["CLM_PMT_AMT"].transform("mean")

print("✓ Feature 2 created!")
print(f"  Overall average claim: ${data['CLM_PMT_AMT'].mean():.2f}")
print(f"  Average of patient averages: ${data['avg_amt_per_patient'].mean():.2f}")

# Show examples
print("\nSample patients with their averages:")
print(data[["DESYNPUF_ID", "CLM_PMT_AMT", "avg_amt_per_patient", "claims_per_patient"]].head(10))

# ========================================
# FEATURE 3: Deviation ratio (THE MAGIC!)
# ========================================
print("\nCreating Feature 3: amt_deviation_ratio...")

data["amt_deviation_ratio"] = data["CLM_PMT_AMT"] / data["avg_amt_per_patient"]

print("✓ Feature 3 created!")
print(f"\nDeviation ratio statistics:")
print(f"  Average ratio: {data['amt_deviation_ratio'].mean():.2f}x")
print(f"  Median ratio: {data['amt_deviation_ratio'].median():.2f}x")
print(f"  Max ratio: {data['amt_deviation_ratio'].max():.2f}x")

# Find suspicious claims (deviation > 2x)
suspicious = data[data["amt_deviation_ratio"] > 2.0]
print(f"\n🚨 Claims that are 2x+ patient's average: {len(suspicious)} ({100*len(suspicious)/len(data):.1f}%)")

# Find VERY suspicious claims (deviation > 5x)
very_suspicious = data[data["amt_deviation_ratio"] > 5.0]
print(f"🚨🚨 Claims that are 5x+ patient's average: {len(very_suspicious)} ({100*len(very_suspicious)/len(data):.2f}%)")

# Show top 10 most suspicious claims
print("\n🔥 TOP 10 MOST SUSPICIOUS CLAIMS:")
top_suspicious = data.nlargest(10, "amt_deviation_ratio")
print(top_suspicious[["DESYNPUF_ID", "CLM_PMT_AMT", "avg_amt_per_patient",  "amt_deviation_ratio", "claims_per_patient"]])

# ========================================
# FEATURE 4: Amount percentile
# ========================================
print("\nCreating Feature 4: amt_percentile...")

data["amt_percentile"] = (
    data["CLM_PMT_AMT"]
    .rank(method="average", pct=True)
    * 100
)


print("✓ Feature 4 created!")
print(f"\nPercentile breakdown:")
print(f"  95th percentile amount: ${data['CLM_PMT_AMT'].quantile(0.95):.2f}")
print(f"  99th percentile amount: ${data['CLM_PMT_AMT'].quantile(0.99):.2f}")
print(f"  Top 1% threshold: ${data['CLM_PMT_AMT'].quantile(0.99):.2f}")

# Count claims in top 5%
top_5_percent = data[data["amt_percentile"] > 95]
print(f"\n🚨 Claims in top 5% (>95th percentile): {len(top_5_percent)} ({100*len(top_5_percent)/len(data):.1f}%)")

# Show all features together
print("\n📊 SAMPLE WITH ALL FEATURES:")
sample = data[["DESYNPUF_ID", "CLM_PMT_AMT", "claims_per_patient",  "avg_amt_per_patient", "amt_deviation_ratio", "amt_percentile"]].head(10)
print(sample)

# Save features
data.to_csv("data_with_features.csv", index=False)
print("\n✅ All features saved to 'data_with_features.csv'")


# ========================================
# FEATURE 5: Provider Risk Intensity
# ========================================
print("\nCreating Feature 5: provider_risk_intensity...")

# 🔧 FIX 1: Handle missing provider IDs
data["AT_PHYSN_NPI"] = data["AT_PHYSN_NPI"].fillna("UNKNOWN")

# Step 1: Mark which claims are in top 5% (already have amt_percentile)
data["is_extreme_claim"] = (data["amt_percentile"] > 95).astype(int)

# Step 2: For each provider, count how many extreme claims they have
data["provider_extreme_count"] = (
    data.groupby("AT_PHYSN_NPI")["is_extreme_claim"]
    .transform("sum")
)

# Step 3: For each provider, count their total claims
data["provider_total_claims"] = (
    data.groupby("AT_PHYSN_NPI")["CLM_ID"]
    .transform("count")
)

# Step 4: Calculate the ratio (this is the RISK INTENSITY)
# 🔧 FIX 2: Protect against division-by-zero
data["provider_risk_intensity"] = (
    data["provider_extreme_count"] / data["provider_total_claims"]
).fillna(0)

# 🔧 FIX 3: Only trust providers with 10+ claims (statistical validity)
# For providers with < 10 claims, set risk intensity to 0 (insufficient data)
data["provider_risk_intensity"] = data["provider_risk_intensity"].where(
    data["provider_total_claims"] >= 10, 
    0  # Insufficient data → neutral score
)

print("✓ Feature 5 created!")
print(f"\nProvider Risk Intensity Statistics:")
print(f"  Average risk intensity: {data['provider_risk_intensity'].mean():.2%}")
print(f"  Median risk intensity: {data['provider_risk_intensity'].median():.2%}")
print(f"  Max risk intensity: {data['provider_risk_intensity'].max():.2%}")

# Audit: Check for UNKNOWN providers
unknown_count = (data["AT_PHYSN_NPI"] == "UNKNOWN").sum()
print(f"\n📊 Claims with UNKNOWN provider: {unknown_count} ({100*unknown_count/len(data):.1f}%)")

# Audit: Check providers below minimum threshold
low_volume = (data["provider_total_claims"] < 10).sum()
print(f"📊 Claims from providers with <10 claims (excluded from risk calc): {low_volume} ({100*low_volume/len(data):.1f}%)")

# Find high-risk providers (>20% extreme claims)
high_risk_providers = data[
    (data["provider_risk_intensity"] > 0.20) & 
    (data["provider_total_claims"] >= 10)
]
print(f"\n🚨 Claims from high-volume providers with >20% extreme claims: {len(high_risk_providers)} ({100*len(high_risk_providers)/len(data):.1f}%)")

# Show top 10 riskiest providers (min 10 claims)
print("\n🔥 TOP 10 RISKIEST PROVIDERS (min 10 claims):")
top_risky = data[data["provider_total_claims"] >= 10].nlargest(10, "provider_risk_intensity")
print(top_risky[["AT_PHYSN_NPI", "CLM_PMT_AMT", "provider_extreme_count", 
                 "provider_total_claims", "provider_risk_intensity"]])

print("\n📊 SAMPLE WITH ALL 5 FEATURES:")
sample = data[[
    "DESYNPUF_ID", 
    "AT_PHYSN_NPI",
    "CLM_PMT_AMT", 
    "claims_per_patient",
    "amt_deviation_ratio", 
    "amt_percentile",
    "provider_risk_intensity"
]].head(10)
print(sample)

# ========================================
# ANALYSIS / INTERPRETATION (NOT FEATURES)
# ========================================
print("\n" + "="*50)
print("PROVIDER ANALYSIS (min 10 claims)")
print("="*50)

provider_summary = (
    data.groupby("AT_PHYSN_NPI")
        .agg(
            total_claims=("CLM_ID", "count"),
            extreme_claims=("provider_extreme_count", "first"),  # All rows have same value
            risk_intensity=("provider_risk_intensity", "first"),  # All rows have same value
            avg_amount=("CLM_PMT_AMT", "mean")
        )
)

# Filter to providers with 10+ claims
provider_summary = provider_summary[provider_summary["total_claims"] >= 10]

print(f"\nProviders with 10+ claims: {len(provider_summary)}")
print("\nTop 10 high-risk providers:")
print(provider_summary.sort_values("risk_intensity", ascending=False).head(10))

# Save updated data
data.to_csv(FEATURES_PATH, index=False)
print(f"✅ All 5 features saved to {FEATURES_PATH}")