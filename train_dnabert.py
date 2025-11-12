# ==============================================
# 🧠 Train DNABERT for Autism Mutation Detection
# ==============================================
import os, json, warnings, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample
from torch.optim import AdamW
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------ Reproducibility ------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ------------------ Paths & Config -------------------
DATA_CSV = "autism_clean_balanced.csv"   # from clean_dataset.py
MODEL_NAME = "zhihan1996/DNA_bert_6"
SAVE_DIR = "saved_model"
WEIGHTS_PATH = os.path.join(SAVE_DIR, "autism_dnabert.pt")
CONFIG_PATH = os.path.join(SAVE_DIR, "training_config.json")

MAX_LEN = 128
BATCH_SIZE = 8
EPOCHS = 15
LR = 2e-5
KMER = 6

# ------------------ Device / CUDA --------------------
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"🟢 CUDA Enabled: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ CUDA not found — running on CPU")

# ------------------ Utils ---------------------------
def dna_to_kmers(seq: str, k: int = KMER) -> str:
    seq = (seq or "").upper().replace("N", "")
    return " ".join([seq[i:i+k] for i in range(len(seq)-k+1)]) if len(seq) >= k else seq

# ------------------ Load Data -----------------------
df = pd.read_csv(DATA_CSV)
print(f"📂 Loaded dataset: {df.shape}")
print(df.head())

# Normalize labels again (defensive)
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
df = df[df["asd_label"].isin(["autism-affected", "not affected"])]
df = df.dropna(subset=["sequence", "gene_symbol", "mutation_type"])
df = df[df["sequence"].str.len() >= 20]

# Balance strictly by count (defensive)
maj = df[df["asd_label"] == "not affected"]
minr = df[df["asd_label"] == "autism-affected"]
n = min(len(maj), len(minr))
df_bal = pd.concat([
    resample(maj, replace=False, n_samples=n, random_state=SEED),
    resample(minr, replace=False, n_samples=n, random_state=SEED),
], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

print(f"\n✅ Balanced dataset size: {len(df_bal)} ({n} per class)")
print(df_bal["asd_label"].value_counts())

# Encode labels + exact training text format
label_map = {"autism-affected": 1, "not affected": 0}
df_bal["label"] = df_bal["asd_label"].map(label_map)
df_bal["input_text"] = (
    df_bal["gene_symbol"].astype(str).str.strip()
    + " [GENE] "
    + df_bal["sequence"].apply(lambda s: dna_to_kmers(s, KMER))
    + " [MUT] "
    + df_bal["mutation_type"].astype(str).str.lower().str.strip()
)

train_df, test_df = train_test_split(df_bal, test_size=0.2, stratify=df_bal["label"], random_state=SEED)

# ------------------ Dataset -------------------------
class DNADataset(Dataset):
    def __init__(self, df, tokenizer, max_len=MAX_LEN):
        self.texts = df["input_text"].tolist()
        self.labels = df["label"].tolist()
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx],
            add_special_tokens=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }

# ------------------ Model ---------------------------
class DNABERTClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels=2):
        super().__init__()
        try:
            self.bert = BertModel.from_pretrained(model_name, use_safetensors=True)
        except Exception:
            self.bert = BertModel.from_pretrained(model_name)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_labels)
    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.drop(out.pooler_output)
        return self.fc(x)

# ------------------ Tokenizer / Loaders -------------
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
train_ds = DNADataset(train_df, tokenizer)
test_ds  = DNADataset(test_df, tokenizer)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, pin_memory=True)

# ------------------ Train Setup ---------------------
model = DNABERTClassifier(MODEL_NAME).to(device)
opt = AdamW(model.parameters(), lr=LR)
crit = nn.CrossEntropyLoss()
total_steps = max(1, len(train_loader) * 5)
sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=0, num_training_steps=total_steps)

scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

# ------------------ Train Loop ----------------------
if __name__ == "__main__":
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            mask      = batch["attention_mask"].to(device, non_blocking=True)
            labels    = batch["labels"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(input_ids, mask)
                loss = crit(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += loss.item()

        print(f"✅ Epoch {epoch}/{EPOCHS} | Avg Loss: {total_loss/len(train_loader):.4f}")

    # ------------------ Evaluate -------------------
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            mask      = batch["attention_mask"].to(device)
            labels    = batch["labels"].to(device)
            logits = model(input_ids, mask)
            preds += torch.argmax(logits, dim=1).cpu().tolist()
            trues += labels.cpu().tolist()

    acc = accuracy_score(trues, preds)
    print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")
    print(classification_report(trues, preds, target_names=["Not Affected", "Autism-Affected"]))

    # ------------------ Save -----------------------
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    cfg = {
        "model_name": MODEL_NAME,
        "max_len": MAX_LEN,
        "kmer": KMER,
        "label_map": label_map,
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"💾 Saved weights → {WEIGHTS_PATH}")
    print(f"💾 Saved config  → {CONFIG_PATH}")
