import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load dataset
with open("dataset.json", "r") as f:
    data = json.load(f)

inputs = [item["input"] for item in data]
outputs = [item["output"] for item in data]

# Generate embeddings for dataset inputs
embeddings = model.encode(inputs)

def get_similar_response(query, threshold=0.70):
    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    max_index = np.argmax(similarities)
    max_score = similarities[max_index]

    if max_score >= threshold:
        return outputs[max_index]
    return None
