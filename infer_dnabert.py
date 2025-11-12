# ==============================================
# 🔬 Inference Only — DNABERT Autism Detector
# (No retraining. Loads saved weights+config.)
# ==============================================
import os, json
import torch
import numpy as np
from transformers import BertTokenizer, BertModel
import torch.nn as nn

SAVE_DIR = "saved_model"
WEIGHTS_PATH = os.path.join(SAVE_DIR, "autism_dnabert.pt")
CONFIG_PATH  = os.path.join(SAVE_DIR, "training_config.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Inference device: {device}")

# ---------- Load config ----------
with open(CONFIG_PATH, "r") as f:
    cfg = json.load(f)

MODEL_NAME = cfg["model_name"]
MAX_LEN    = int(cfg["max_len"])
KMER       = int(cfg["kmer"])
LABEL_MAP  = cfg["label_map"]  # {"autism-affected":1,"not affected":0}
IDX2LABEL  = {v:k for k,v in LABEL_MAP.items()}

def dna_to_kmers(seq: str, k: int = KMER) -> str:
    seq = (seq or "").upper().replace("N", "")
    return " ".join([seq[i:i+k] for i in range(len(seq)-k+1)]) if len(seq) >= k else seq

# ---------- Model ----------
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

# ---------- Load tokenizer + model + weights ----------
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model = DNABERTClassifier(MODEL_NAME).to(device)
try:
    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
except TypeError:
    # Older torch version fallback
    state = torch.load(WEIGHTS_PATH, map_location=device)
model.load_state_dict(state)
model.eval()

def predict_autism(sequence: str, mutation_type: str, gene_symbol: str = "GENE", threshold: float = 0.7):
    """
    Returns (label, probs) where probs = [p_not_affected, p_autism_affected]
    """
    text = (
        f"{gene_symbol.strip()} [GENE] "
        f"{dna_to_kmers(sequence, KMER)} [MUT] "
        f"{(mutation_type or 'unknown').lower().strip()}"
    )
    enc = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    label = "Autism-Affected" if probs[1] >= threshold else "Not Affected"
    return label, probs

# ---------- Demo ----------
if __name__ == "__main__":
    tests = [
        # Autism-risk style
        ("GCTAGCTAGCTAGCTGATCGTAGCTAGCTAGCTGATCGTAGCTA", "frameshift", "SHANK3"),
        ("CGTAGCTAGCTGATCGTAGCTAGCTAGCTAGCTA", "nonsense", "SCN2A"),
        ("CGTAGCTAGCTGATCGTACGTAGCTGATCGTAGCTAGCTA", "missense", "GRIN2B"),
        # Neutral / control style
        ("ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT", "synonymous", "GAPDH"),
        ("TGCATGCATGCATGCATGCATGCATGCATGCATGCATGCA", "synonymous", "ACTB"),
    ]

    print("\n🧠 Autism Mutation Inference\n")
    for seq, mut, gene in tests:
        label, probs = predict_autism(seq, mut, gene)
        print(f"Gene={gene:<8} Mut={mut:<10} → {label:<15} | NotAff={probs[0]:.3f}, Aff={probs[1]:.3f}")
