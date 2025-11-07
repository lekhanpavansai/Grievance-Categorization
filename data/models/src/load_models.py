from transformers import BertForSequenceClassification, BertTokenizer
import numpy as np

# Load classifier and tokenizer
model = BertForSequenceClassification.from_pretrained("models/classifier/")
tokenizer = BertTokenizer.from_pretrained("models/classifier/")

# Load embeddings
embeddings = np.load("models/embeddings/policy_embeddings.npy")
print("Models and embeddings loaded!")
print("Embeddings shape:", embeddings.shape)
