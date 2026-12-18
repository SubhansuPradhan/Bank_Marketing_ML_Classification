from multiprocessing.reduction import duplicate
import pandas as pd 
from pathlib import Path 

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data/raw/bank.csv"
PROCESSED_DIR = ROOT / "data/processed"

df = pd.read_csv(RAW_DIR)

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
)

duplicates = df.duplicated().sum()
print(f"Duplicates: {duplicate}")

df = df.drop_duplicates()

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip().str.lower()

print(f"Missing values: \n {df.isnull().sum()}")

df = df[df["y"].isin(["yes", "no"])]

df.to_csv(
    PROCESSED_DIR / "bank_cleaned.csv",
    index=False
)

print("\nCleaning Completed")




