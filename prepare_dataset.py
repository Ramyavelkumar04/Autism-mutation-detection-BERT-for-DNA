# ==============================================
# 🧹 Clean + Balance Autism Dataset (FINAL)
# ==============================================
import pandas as pd
import random
import re
from sklearn.utils import resample

INPUT_FILE  = "autism_clean_ready_extended.csv"
OUTPUT_FILE = "autism_clean_ready_balanced.csv"

def is_valid_dna(seq):
    """Keep only valid DNA sequences."""
    return isinstance(seq, str) and bool(re.fullmatch(r"[ATGCatgc]+", seq)) and len(seq) >= 20

print(f"📂 Loading dataset: {INPUT_FILE}")
df = pd.read_csv(INPUT_FILE)
print(f"🔍 Original shape: {df.shape}")

# Normalize labels
df["asd_label"] = (
    df["asd_label"]
    .astype(str)
    .str.lower()
    .str.strip()
    .replace({
        "asd": "autism-affected",
        "autism": "autism-affected",
        "autism-affected": "autism-affected",
        "non-asd": "not affected",
        "control": "not affected",
        "not affected": "not affected",
    })
)

# Remove invalid / error rows
df = df[df["sequence"].apply(is_valid_dna)]
df = df[df["asd_label"].isin(["autism-affected", "not affected"])]

# Balance
df_major = df[df["asd_label"] == "not affected"]
df_minor = df[df["asd_label"] == "autism-affected"]
min_len = min(len(df_major), len(df_minor))
df_bal = pd.concat([
    resample(df_major, replace=False, n_samples=min_len, random_state=42),
    resample(df_minor, replace=False, n_samples=min_len, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

# Add synthetic neutral examples
def random_dna(length=80):
    return "".join(random.choices("ATGC", k=length))

extra_controls = pd.DataFrame({
    "gene_symbol": ["RELN", "CNTNAP2", "SLC9A9", "OXTR", "GABRB3"],
    "sequence": [random_dna() for _ in range(5)],
    "mutation_type": ["synonymous"] * 5,
    "asd_label": ["not affected"] * 5
})

df_bal = pd.concat([df_bal, extra_controls], ignore_index=True)

print(f"✅ Cleaned dataset: {df_bal.shape}")
print(df_bal['asd_label'].value_counts())

df_bal.to_csv(OUTPUT_FILE, index=False)
print(f"💾 Saved cleaned dataset to: {OUTPUT_FILE}")
