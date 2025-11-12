import torch
from transformers import BertTokenizer
from autism_mutation_detection_transformer import DNABERTClassifier, predict_autism

# --------------------------------------------------------
# Load model and tokenizer
# --------------------------------------------------------
model_name = "zhihan1996/DNA_bert_6"
tokenizer = BertTokenizer.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DNABERTClassifier(model_name)
model.load_state_dict(torch.load("saved_model/autism_dnabert.pt", weights_only=True))
model.to(device)
model.eval()

# --------------------------------------------------------
# Predict new sequence
# --------------------------------------------------------
print("\n🧠 Autism Mutation Inference")
seq = "ATCGGCTAGCTAGCTAGCTAAGCTAGCTAAGCTAGC"
mutation = "frameshift"

result = predict_autism(seq, mutation)
print(f"Prediction for input: {result}")
