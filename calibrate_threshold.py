import json, os
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

SAVE_DIR = "saved_model"
WEIGHTS_PATH = os.path.join(SAVE_DIR, "autism_dnabert.pt")
CONFIG_PATH  = os.path.join(SAVE_DIR, "training_config.json")
VAL_CSV = "autism_clean_balanced.csv"   # reuse; we'll split inside here

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(CONFIG_PATH, "r") as f:
    cfg = json.load(f)

MODEL_NAME = cfg["model_name"]
MAX_LEN    = int(cfg["max_len"])
KMER       = int(cfg["kmer"])
LABEL_MAP  = cfg["label_map"]

def dna_to_kmers(seq, k=KMER):
    seq = (seq or "").upper().replace("N", "")
    return " ".join([seq[i:i+k] for i in range(len(seq)-k+1)]) if len(seq) >= k else seq

class DNABERTClassifier(nn.Module):
    def __init__(self, model_name, num_labels=2):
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

# load model
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model = DNABERTClassifier(MODEL_NAME).to(device)
state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True) if "weights_only" in torch.load.__code__.co_varnames else torch.load(WEIGHTS_PATH, map_location=device)
model.load_state_dict(state)
model.eval()

# load data and create a small validation split
from sklearn.model_selection import train_test_split
df = pd.read_csv(VAL_CSV)
df["asd_label"] = df["asd_label"].str.lower().str.strip()
df = df[df["asd_label"].isin(["autism-affected","not affected"])]
df["y"] = df["asd_label"].map({"autism-affected":1,"not affected":0})
_, val = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)

# get probabilities
probs, ys = [], []
for _, r in val.iterrows():
    text = f"{r['gene_symbol']} [GENE] {dna_to_kmers(r['sequence'])} [MUT] {str(r['mutation_type']).lower().strip()}"
    enc = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(enc["input_ids"], enc["attention_mask"])
        p = torch.softmax(logits, dim=1).cpu().numpy()[0][1]  # autism probability
    probs.append(p); ys.append(r["y"])

probs = np.array(probs); ys = np.array(ys)

# sweep thresholds
grid = np.linspace(0.3, 0.9, 61)  # 0.30–0.90 step 0.01
best = {}
best["max_f1"] = max(((t, *precision_recall_fscore_support(ys, probs>=t, average="binary")[:3]) for t in grid), key=lambda x: x[3])
# Youden’s J (sensitivity+specificity-1)
from sklearn.metrics import confusion_matrix
def youden(t):
    yhat = probs>=t
    tn, fp, fn, tp = confusion_matrix(ys, yhat).ravel()
    sens = tp/(tp+fn+1e-9); spec = tn/(tn+fp+1e-9)
    return t, sens, spec, sens+spec-1
best["youden"] = max((youden(t) for t in grid), key=lambda x: x[3])

# threshold for ≈95% sensitivity (catch positives)
def sens95():
    cand = []
    for t in grid:
        yhat = probs>=t
        tn, fp, fn, tp = confusion_matrix(ys, yhat).ravel()
        sens = tp/(tp+fn+1e-9)
        if sens >= 0.95: cand.append((t, sens))
    return min(cand, key=lambda x: x[0]) if cand else (0.5, None)
best["sens95"] = sens95()

print("\n📏 Threshold suggestions")
print(f"• Max F1         → threshold={best['max_f1'][0]:.2f}  (P={best['max_f1'][1]:.2f}, R={best['max_f1'][2]:.2f}, F1={best['max_f1'][3]:.2f})")
print(f"• Youden’s J     → threshold={best['youden'][0]:.2f}  (Sens={best['youden'][1]:.2f}, Spec={best['youden'][2]:.2f})")
print(f"• ≥95% Sensitivity→ threshold={best['sens95'][0]:.2f}")

# save chosen default (pick what you prefer; here we pick Max F1)
chosen = float(best["max_f1"][0])
cfg["default_threshold"] = chosen
with open(CONFIG_PATH, "w") as f:
    json.dump(cfg, f, indent=2)
print(f"\n💾 Saved default_threshold={chosen:.2f} to {CONFIG_PATH}")
