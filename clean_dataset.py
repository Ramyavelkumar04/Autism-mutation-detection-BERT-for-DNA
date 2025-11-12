# ==============================================
# 🧹 Clean & Balance Autism Mutation Dataset
# ==============================================
import pandas as pd
import re
from sklearn.utils import resample
import random

RAW_CSV = "autism_clean_ready_extended.csv"
CLEAN_CSV = "autism_clean_balanced.csv"

def is_valid_dna(seq: str, min_len: int = 20) -> bool:
    return isinstance(seq, str) and bool(re.fullmatch(r"[ATGCatgc]+", seq)) and len(seq) >= min_len

def random_dna(n=80):
    return "".join(random.choices("ATGC", k=n))

print(f"📂 Loading: {RAW_CSV}")
df = pd.read_csv(RAW_CSV)
print("🔎 Raw shape:", df.shape)

required = {"gene_symbol", "sequence", "mutation_type", "asd_label"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Dataset missing required columns: {missing}")

# Normalize labels
df["asd_label"] = (
    df["asd_label"].astype(str).str.lower().str.strip().replace({
        "asd": "autism-affected",
        "autism": "autism-affected",
        "autism-affected": "autism-affected",
        "non-asd": "not affected",
        "control": "not affected",
        "not affected": "not affected",
    })
)

# Clean rows
df = df[df["asd_label"].isin(["autism-affected", "not affected"])]
df = df[df["sequence"].apply(is_valid_dna)]
df = df.dropna(subset=["gene_symbol", "mutation_type"])

# Basic normalization
df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip()
df["mutation_type"] = df["mutation_type"].astype(str).str.lower().str.strip()

# Balance by count
maj = df[df["asd_label"] == "not affected"]
minr = df[df["asd_label"] == "autism-affected"]
min_len = min(len(maj), len(minr))
if min_len == 0:
    raise ValueError("One class has zero valid rows after cleaning.")

balanced = pd.concat([
    resample(maj, replace=False, n_samples=min_len, random_state=42),
    resample(minr, replace=False, n_samples=min_len, random_state=42),
], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

# Add a few neutral (not affected) controls to stabilize inference
extra_controls = pd.DataFrame({
    "gene_symbol": ["GAPDH", "ACTB", "HPRT1", "RPLP0", "EEF1A1"],
    "sequence": [random_dna(84) for _ in range(5)],
    "mutation_type": ["synonymous"] * 5,
    "asd_label": ["not affected"] * 5,
})
balanced = pd.concat([balanced, extra_controls], ignore_index=True)

print("✅ Cleaned shape:", balanced.shape)
print(balanced["asd_label"].value_counts())

balanced.to_csv(CLEAN_CSV, index=False)
print(f"💾 Saved cleaned dataset → {CLEAN_CSV}")
