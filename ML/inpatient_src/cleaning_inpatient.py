import pandas as pd
from pathlib import Path

# Paths (ALWAYS use these)
DATA_DIR = Path("data/inpatient")
RAW_PATH = DATA_DIR / "inpatient_raw.csv"
CLEANED_PATH = DATA_DIR / "cleaned_claims_data.csv"

# Load dataset
df = pd.read_csv(RAW_PATH, low_memory=False)

# Select relevant columns (ONLY PROVIDER COLUMN CHANGED)
cols = ["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT", "PRVDR_NUM", "CLM_ID"]
data = df[cols].copy()

print("BEFORE CLEANING")
print(f"Total rows: {len(data)}")
print(f"Missing values:\n{data.isnull().sum()}\n")

# ===== CLEANING STARTS HERE =====

# 1. Convert date from integer (20090415) to datetime (2009-04-15)
data["CLM_FROM_DT"] = pd.to_datetime(data["CLM_FROM_DT"], format='%Y%m%d', errors='coerce')

# 2. Remove rows with missing payment amounts
data = data.dropna(subset=["CLM_PMT_AMT"])

# 3. Remove rows with missing dates
data = data.dropna(subset=["CLM_FROM_DT"])

# 4. Remove rows with missing patient IDs
data = data.dropna(subset=["DESYNPUF_ID"])

# 5. Remove invalid payment amounts (≤ 0)
data = data[data["CLM_PMT_AMT"] > 0]

# 6. Sort by date (oldest to newest)
data = data.sort_values("CLM_FROM_DT").reset_index(drop=True)

# ===== CLEANING ENDS HERE =====

print("AFTER CLEANING")
print(f"Total rows: {len(data)}")
print(f"Missing values:\n{data.isnull().sum()}\n")
print(f"First 5 rows:\n{data.head()}\n")
print(f"Date range: {data['CLM_FROM_DT'].min()} to {data['CLM_FROM_DT'].max()}")
print(f"\nPayment amount stats:")
print(data['CLM_PMT_AMT'].describe())

# Save cleaned data
data.to_csv(CLEANED_PATH, index=False)
print(f"\n✅ Cleaned data saved to {CLEANED_PATH}")