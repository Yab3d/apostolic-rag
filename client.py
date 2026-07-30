import numpy as np 
from sentence_transformers import SentenceTransformer
def cosine_similarity(a,b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
model = SentenceTransformer('all-MiniLM-L6-v2')

chunks = [
    "Employees receive 21 days of annual leave per calendar year.",
    "Loan approval requires a minimum credit score and income verification.",
    "IT password resets can be requested through the self-service portal.",
]

chunk_vectors = model.encode(chunks, batch_size=32, show_progress_bar=True)
print(chunk_vectors.shape) 




