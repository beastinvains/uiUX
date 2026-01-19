import pandas as pd
from pathlib import Path

# Paths (consistent with rest of project)
DATA_DIR = Path("data/inpatient")
RAW_PATH = DATA_DIR / "inpatient_raw.csv"

df = pd.read_csv(RAW_PATH)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nSample rows:")
print(df.head())
