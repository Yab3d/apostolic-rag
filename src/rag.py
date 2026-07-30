"""
rag.py — hybrid retrieval (dense cosine + BM25) + Gemini answer generation
"""

import json
import math
import re
import os
from pathlib import Path
from collections import Counter

from dotenv import load_dotenv
load_dotenv(Path.home() / "Documents" / "llm" / ".env")  # ← add this

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder

from google import genai
import math
import re
import os
from pathlib import Path
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai

# ── Paths ──────────────────────────────────────────────────────────────────────
STORE_PATH   = Path.home() / "Documents" / "llm" / "store"
CHUNKS_FILE  = STORE_PATH / "chunks.json"
VECTORS_FILE = STORE_PATH / "vectors.npy"

# ── Load once at import time ───────────────────────────────────────────────────
print("Loading chunks and vectors...")
chunks  = json.loads(CHUNKS_FILE.read_text())
vectors = np.load(VECTORS_FILE)                     # shape (N, 384)
model   = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
client  = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
print(f"  ✅ {len(chunks)} chunks loaded")

# ── BM25 helpers ───────────────────────────────────────────────────────────────
def tokenize(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())

corpus_tokens = [tokenize(c["text"]) for c in chunks]
doc_freqs     = Counter()
for tokens in corpus_tokens:
    doc_freqs.update(set(tokens))

N     = len(chunks)
avgdl = sum(len(t) for t in corpus_tokens) / N
K1, B = 1.5, 0.75

def bm25_scores(query: str) -> np.ndarray:
    q_tokens = tokenize(query)
    scores   = np.zeros(N)
    for term in q_tokens:
        df  = doc_freqs.get(term, 0)
        if df == 0:
            continue
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        for i, doc_tokens in enumerate(corpus_tokens):
            tf  = doc_tokens.count(term)
            dl  = len(doc_tokens)
            scores[i] += idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * dl / avgdl))
    return scores

def rerank(query: str, results: list[dict], top_k: int = 5) -> list[dict]:
    """
    Re-rank retrieved chunks by reading query + chunk together.
    
    Instead of scoring them separately, the cross-encoder reads
    the query and each chunk as a PAIR and scores their relevance.
    
    We retrieve 20 candidates first, then re-rank to top_k.
    """
    if not results:
        return results

    # Build pairs: [query, chunk_text] for each result
    pairs = [[query, r["text"]] for r in results]

    # Cross-encoder scores each pair together
    scores = reranker.predict(pairs)

    # Attach rerank score to each result
    for i, result in enumerate(results):
        result["rerank_score"] = float(scores[i])

    # Sort by rerank score descending, return top_k
    reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


def expand_query(query: str) -> list[str]:
    """
    Ask Gemini to rephrase the query using vocabulary
    the Apostolic Fathers texts actually use.
    Returns original query + 3 expansions.
    """
    prompt = f"""You are a scholar of early Christian literature and the Apostolic Fathers.

A user asked: "{query}"

Generate 3 alternative search queries that:
1. Use vocabulary and terminology found in 1st-2nd century Christian texts
2. Include Greek-derived terms (bishop, presbyter, deacon, epistle etc.)
3. Cover related concepts the Apostolic Fathers would discuss

Return ONLY a JSON array of 3 strings, nothing else. No explanation. No markdown.
Example: ["query one here", "query two here", "query three here"]"""

    try:
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt,
        )
        raw = response.text.strip()
        # Clean any accidental markdown backticks
        raw = raw.replace("```json", "").replace("```", "").strip()
        expansions = json.loads(raw)
        if isinstance(expansions, list):
            return [query] + expansions[:3]
    except Exception as e:
        print(f"  ⚠️ Query expansion failed: {e}")

    # Fallback: just return original query
    return [query]

# ── Hybrid retrieval ───────────────────────────────────────────────────────────
def retrieve(query: str, top_k: int = 20, alpha: float = 0.6) -> list[dict]:
    """alpha = weight for dense score (1-alpha = BM25 weight)"""
    q_vec   = model.encode([query])[0]
    
    # Dense cosine similarity
    norms   = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_vec)
    dense   = np.dot(vectors, q_vec) / np.where(norms == 0, 1e-9, norms)
    
    # BM25
    sparse  = bm25_scores(query)
    
    # Normalize both to [0, 1]
    def norm01(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-9)
    
    combined = alpha * norm01(dense) + (1 - alpha) * norm01(sparse)
    top_idx  = np.argsort(combined)[::-1][:top_k]
    
    results = []
    for i in top_idx:
        results.append({
            **chunks[i],
            "score":        float(combined[i]),
            "dense_score":  float(dense[i]),
            "bm25_score":   float(sparse[i]),
        })
    return results

# ── Answer generation ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable scholar of early Christian literature, 
specializing in the Apostolic Fathers. Your role is to answer questions using 
the provided source passages from the Apostolic Fathers accurately and clearly.

Guidelines:
- Ground every claim in the provided passages
- Cite sources by name (e.g. "In Ignatius to the Ephesians, Chapter 5...")
- Be scholarly but accessible
- If the passages don't contain enough to answer, say so honestly
- Do not speculate beyond what the texts say"""

def answer(query: str, top_k: int = 5) -> dict:
    # Step 1: expand query into 4 variants
    queries = expand_query(query)
    print(f"  🔍 Query expansions: {queries}")

    # Step 2: retrieve candidates for each query, merge and deduplicate
    seen_ids = set()
    all_candidates = []
    for q in queries:
        results = retrieve(q, top_k=20)
        for r in results:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                all_candidates.append(r)

    print(f"  📚 Total unique candidates: {len(all_candidates)}")
    
    context = "\n\n---\n\n".join(
        f"[{r['source']}]\n{r['text']}" for r in results
    )
    
    prompt = f"""Using these passages from the Apostolic Fathers, answer the question.

PASSAGES:
{context}

QUESTION: {query}

ANSWER:"""

    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=prompt,
        config={"system_instruction": SYSTEM_PROMPT}
    )
    
    return {
        "query":   query,
        "answer":  response.text,
        "sources": results,
    }
