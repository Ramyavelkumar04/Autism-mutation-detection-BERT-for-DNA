# ==============================================
# 🧬 DNABERT Autism Mutation Inference
# ==============================================
import torch
from transformers import BertTokenizer, BertModel
from autism_mutation_detection_transformer import DNABERTClassifier, dna_to_kmers
import pandas as pd

model_name = "zhihan1996/DNA_bert_6"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"✅ Loaded trained DNABERT model for inference ({device})")

# Load model
model = DNABERTClassifier(model_name)
model.load_state_dict(torch.load("saved_model/autism_dnabert.pt", map_location=device, weights_only=True))
model.to(device)
model.eval()

tokenizer = BertTokenizer.from_pretrained(model_name)

def predict_autism(sequence, mutation_type, gene="GENE"):
    text = dna_to_kmers(sequence) + f" [GENE] {gene} [MUT] {mutation_type}"
    enc = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        outputs = model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
    label = "Autism-Affected" if probs[1] > 0.6 else "Not Affected"
    return label, probs

# Test predictions
tests = [
    ("ATGCGTACGTACGTACGTACGTACGTACGTACGTACGTA", "frameshift", "SHANK3"),
    ("TACGCGATCGTAGCTAGCTAGCTGATCGTACGTAGCTAGC", "synonymous", "RELN"),
    ("GCTAGCTAGCTGATCGTAGCTAGCATCGATGCTAGCTAGC", "synonymous", "CNTNAP2"),
    ("CGTAGCTAGCTGATCGTACGTAGCTGATCGTAGCTAGCTA", "missense", "GRIN2B"),
]

print("\n🧠 Autism Mutation Inference Tests\n")
for seq, mut, gene in tests:
    label, probs = predict_autism(seq, mut, gene)
    print(f"Gene={gene:<8} Mut={mut:<10} → {label} | NotAff={probs[0]:.3f}, Aff={probs[1]:.3f}")
