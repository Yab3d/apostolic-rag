import json
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

CHUNKS_PATH = "store/chunks.json"
VECTORS_PATH = "store/vectors.npy"

def load_store():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(VECTORS_PATH)
    return chunks, vectors

def build_bm25(chunks: list[dict]) -> BM25Okapi:
    tokenized = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(tokenized)

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return b_norm @ a_norm

def retrieve(question: str, chunks: list, vectors: np.ndarray,
             model: SentenceTransformer, top_k: int = 5) -> list[dict]:

    # --- Dense search ---
    question_vector = model.encode(question, convert_to_numpy=True)
    dense_scores = cosine_similarity(question_vector, vectors)

    # Normalize dense scores to 0-1
    dense_min, dense_max = dense_scores.min(), dense_scores.max()
    if dense_max > dense_min:
        dense_norm = (dense_scores - dense_min) / (dense_max - dense_min)
    else:
        dense_norm = dense_scores

    # --- BM25 keyword search ---
    bm25 = build_bm25(chunks)
    tokenized_query = question.lower().split()
    bm25_scores = np.array(bm25.get_scores(tokenized_query))

    # Normalize BM25 scores to 0-1
    bm25_min, bm25_max = bm25_scores.min(), bm25_scores.max()
    if bm25_max > bm25_min:
        bm25_norm = (bm25_scores - bm25_min) / (bm25_max - bm25_min)
    else:
        bm25_norm = bm25_scores

    # --- Combine: 60% dense, 40% BM25 ---
    combined = 0.6 * dense_norm + 0.4 * bm25_norm

    top_indices = np.argsort(combined)[::-1][:top_k]

    results = []
    for idx in top_indices:
        chunk = chunks[idx].copy()
        chunk["score"] = float(combined[idx])
        chunk["dense_score"] = float(dense_norm[idx])
        chunk["bm25_score"] = float(bm25_norm[idx])
        results.append(chunk)

    return results

if __name__ == "__main__":
    print("Loading store and model...")
    chunks, vectors = load_store()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Test the exact quote that failed before
    test_questions = [
        'in which chapter did clement say "For who that had sojourned among you did not approve your most virtuous and steadfast faith?"',
        "What did Ignatius say about bishops?",
        "What does the Didache say about baptism?",
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"QUESTION: {question}")
        print(f"{'='*60}")
        results = retrieve(question, chunks, vectors, model, top_k=3)
        for i, r in enumerate(results):
            print(f"\n  Result {i+1} [{r['citation']}] {r['writing']}")
            print(f"  Combined: {r['score']:.3f} | Dense: {r['dense_score']:.3f} | BM25: {r['bm25_score']:.3f}")
            print(f"  {r['text'][:200]}...")
