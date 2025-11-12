# ==============================================
# 🧠 DNABERT Autism Mutation Detection (FINAL + Auto Threshold Calibration)
# ==============================================
import os
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from sklearn.utils import resample
from tqdm import tqdm

# =====================================================
# 1️⃣ Load Dataset
# =====================================================
file_path = "autism_clean_ready_balanced.csv"
df = pd.read_csv(file_path)

print(f"📂 Loaded dataset: {df.shape}")
print(df.head())

# Validate required columns
required = {"gene_symbol", "sequence", "mutation_type", "asd_label"}
if not required.issubset(df.columns):
    raise ValueError(f"Dataset missing columns: {required - set(df.columns)}")

# DNA to k-mers
def dna_to_kmers(seq, k=6):
    seq = seq.upper().replace("N", "")
    return " ".join([seq[i:i+k] for i in range(len(seq)-k+1)]) if len(seq) >= k else seq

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
df = df[df["asd_label"].isin(["autism-affected", "not affected"])]
df = df[df["sequence"].str.len() >= 20].dropna(subset=["sequence"])

# Balance dataset
df_major = df[df["asd_label"] == "not affected"]
df_minor = df[df["asd_label"] == "autism-affected"]
min_len = min(len(df_major), len(df_minor))
df_bal = pd.concat([
    resample(df_major, replace=False, n_samples=min_len, random_state=42),
    resample(df_minor, replace=False, n_samples=min_len, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n✅ Balanced dataset size: {len(df_bal)} ({min_len} per class)")
print(df_bal["asd_label"].value_counts())

# Label encoding
df_bal["label"] = df_bal["asd_label"].map({"autism-affected": 1, "not affected": 0})
df_bal["input_text"] = (
    df_bal["sequence"].apply(dna_to_kmers)
    + " [GENE] " + df_bal["gene_symbol"]
    + " [MUT] " + df_bal["mutation_type"]
)

train_df, test_df = train_test_split(df_bal, test_size=0.2, stratify=df_bal["label"], random_state=42)

# =====================================================
# 2️⃣ Dataset Class
# =====================================================
class DNADataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.texts = df["input_text"].tolist()
        self.labels = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

    def __len__(self):
        return len(self.texts)

# =====================================================
# 3️⃣ DNABERT Model
# =====================================================
class DNABERTClassifier(nn.Module):
    def __init__(self, model_name, num_labels=2):
        super().__init__()
        try:
            self.bert = BertModel.from_pretrained(model_name, use_safetensors=True)
        except Exception:
            self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.dropout(out.pooler_output)
        return self.fc(x)

# =====================================================
# 4️⃣ Training Setup
# =====================================================
model_name = "zhihan1996/DNA_bert_6"
tokenizer = BertTokenizer.from_pretrained(model_name)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"🟢 CUDA Enabled: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ CUDA not available — running on CPU")

train_dataset = DNADataset(train_df, tokenizer)
test_dataset = DNADataset(test_df, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8)

model = DNABERTClassifier(model_name).to(device)
optimizer = AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

epochs = 15
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

# =====================================================
# 5️⃣ Training Loop
# =====================================================
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(input_ids, mask)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"✅ Epoch {epoch+1}/{epochs} | Avg Loss: {avg_loss:.4f}")

# =====================================================
# 6️⃣ Evaluation
# =====================================================
model.eval()
probs, preds, true_labels = [], [], []
with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids, mask)
        p = torch.softmax(outputs, dim=1).cpu().numpy()
        probs.extend(p)
        preds.extend(np.argmax(p, axis=1))
        true_labels.extend(labels.cpu().numpy())

probs = np.array(probs)
acc = accuracy_score(true_labels, preds)
print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")
print(classification_report(true_labels, preds, target_names=["Not Affected", "Autism-Affected"]))

# =====================================================
# 7️⃣ Automatic Threshold Calibration
# =====================================================
print("\n📏 Calibrating decision threshold...")

best_t, best_f1 = 0.5, 0
for t in np.linspace(0.3, 0.9, 61):
    yhat = (probs[:, 1] >= t).astype(int)
    _, _, f1, _ = precision_recall_fscore_support(true_labels, yhat, average="binary")
    if f1 > best_f1:
        best_f1, best_t = f1, t

tn, fp, fn, tp = confusion_matrix(true_labels, (probs[:, 1] >= best_t).astype(int)).ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
roc = roc_auc_score(true_labels, probs[:, 1])

print(f"✅ Optimal Threshold (Max F1): {best_t:.2f}")
print(f"   Sensitivity: {sensitivity:.3f} | Specificity: {specificity:.3f} | AUC: {roc:.3f}")

# =====================================================
# 8️⃣ Save Model and Config
# =====================================================
os.makedirs("saved_model", exist_ok=True)
torch.save(model.state_dict(), "saved_model/autism_dnabert.pt")

config = {
    "model_name": model_name,
    "max_len": 128,
    "kmer": 6,
    "label_map": {"autism-affected": 1, "not affected": 0},
    "default_threshold": float(best_t)
}

with open("saved_model/training_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\n💾 Model + Config saved to /saved_model/")
print(f"🎯 Default threshold: {best_t:.2f}  (auto-calibrated for best F1)\n")
