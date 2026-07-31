"""
rag.py — hybrid retrieval (dense cosine + BM25) + query expansion + author boosting + cache
"""

import json
import math
import re
import os
from pathlib import Path
from collections import Counter

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai

load_dotenv(Path.home() / "Documents" / "llm" / ".env")

# ── Paths ──────────────────────────────────────────────────────────────────────
STORE_PATH   = Path.home() / "Documents" / "llm" / "store"
CHUNKS_FILE  = STORE_PATH / "chunks.json"
VECTORS_FILE = STORE_PATH / "vectors.npy"

# ── Load once at import time ───────────────────────────────────────────────────
print("Loading chunks and vectors...")
chunks  = json.loads(CHUNKS_FILE.read_text())
vectors = np.load(VECTORS_FILE)
model   = SentenceTransformer("all-MiniLM-L6-v2")
client  = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
print(f"  ✅ {len(chunks)} chunks loaded")

# ── Semantic cache ─────────────────────────────────────────────────────────────
cache_vectors   = []
cache_answers   = []
CACHE_THRESHOLD = 0.95

# ── Author boost map ──────────────────────────────────────────────────────────
AUTHOR_BOOSTS = {
    "ignatius":  "ignatius",
    "clement":   "first-clement",
    "polycarp":  "polycarp",
    "didache":   "didache",
    "barnabas":  "epistle-barnabas",
    "hermas":    "shepherd-of-hermas",
    "diognetus": "epistle-diognetus",
    "papias":    "papias-oracles",
}

# ── BM25 setup ────────────────────────────────────────────────────────────────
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
        df = doc_freqs.get(term, 0)
        if df == 0:
            continue
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        for i, doc_tokens in enumerate(corpus_tokens):
            tf = doc_tokens.count(term)
            dl = len(doc_tokens)
            scores[i] += idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * dl / avgdl))
    return scores

# ── Hybrid retrieval ───────────────────────────────────────────────────────────
def retrieve(query: str, top_k: int = 20, alpha: float = 0.6) -> list[dict]:
    q_vec  = model.encode([query])[0]
    norms  = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_vec)
    dense  = np.dot(vectors, q_vec) / np.where(norms == 0, 1e-9, norms)
    sparse = bm25_scores(query)

    def norm01(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-9)

    combined = alpha * norm01(dense) + (1 - alpha) * norm01(sparse)
    top_idx  = np.argsort(combined)[::-1][:top_k]

    results = []
    for i in top_idx:
        results.append({
            **chunks[i],
            "score":       float(combined[i]),
            "dense_score": float(dense[i]),
            "bm25_score":  float(sparse[i]),
        })
    return results

# ── Author boosting ────────────────────────────────────────────────────────────
def apply_author_boost(query: str, candidates: list[dict]) -> list[dict]:
    """
    If the query mentions a specific author (e.g. 'Ignatius'),
    boost chunks from that author's writings by 40%.
    This ensures Ignatius questions return Ignatius letters first.
    """
    query_lower = query.lower()
    boosted = []
    for c in candidates:
        score = c["score"]
        for author, writing_slug in AUTHOR_BOOSTS.items():
            if author in query_lower and writing_slug in c["writing"]:
                score *= 1.4
                break
        boosted.append({**c, "score": score})
    return boosted

# ── Query expansion ────────────────────────────────────────────────────────────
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
            model="gemini-3.6-flash",
            contents=prompt,
        )
        raw = response.text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        expansions = json.loads(raw)
        if isinstance(expansions, list):
            return [query] + expansions[:3]
    except Exception as e:
        print(f"  ⚠️ Query expansion failed: {e}")
    return [query]

# ── Semantic cache ─────────────────────────────────────────────────────────────
def cache_lookup(query_vec: np.ndarray) -> dict | None:
    if not cache_vectors:
        return None
    cached       = np.stack(cache_vectors)
    norms        = np.linalg.norm(cached, axis=1) * np.linalg.norm(query_vec)
    similarities = np.dot(cached, query_vec) / np.where(norms == 0, 1e-9, norms)
    best_idx     = int(np.argmax(similarities))
    best_score   = float(similarities[best_idx])
    if best_score >= CACHE_THRESHOLD:
        print(f"  ⚡ Cache hit! similarity={best_score:.3f}")
        return cache_answers[best_idx]
    return None

def cache_store(query_vec: np.ndarray, result: dict):
    cache_vectors.append(query_vec)
    cache_answers.append(result)
    print(f"  💾 Cached. Total cached queries: {len(cache_vectors)}")

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable scholar of early Christian literature,
specializing in the Apostolic Fathers. Your role is to answer questions using
the provided source passages from the Apostolic Fathers accurately and clearly.

Guidelines:
- Ground every claim in the provided passages
- Cite sources by name (e.g. "In Ignatius to the Ephesians, Chapter 5...")
- Be scholarly but accessible
- If the passages don't contain enough to answer, say so honestly
- Do not speculate beyond what the texts say"""

# ── Full pipeline ──────────────────────────────────────────────────────────────
def run_pipeline(query: str, top_k: int = 5) -> tuple[list[dict], np.ndarray]:
    """
    Shared pipeline used by both /ask and /ask-stream.
    Returns (reranked_results, query_vec).
    """
    # Step 1: query expansion
    queries = expand_query(query)
    print(f"  🔍 Expansions: {queries}")

    # Step 2: retrieve + deduplicate across all expanded queries
    seen_ids       = set()
    all_candidates = []
    for q in queries:
        results = retrieve(q, top_k=20)
        for r in results:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                all_candidates.append(r)

    print(f"  📚 Unique candidates: {len(all_candidates)}")

    # Step 3: author boosting
    boosted = apply_author_boost(query, all_candidates)

    # Step 4: sort by score, take top_k
    final = sorted(boosted, key=lambda x: x["score"], reverse=True)[:top_k]

    return final

# ── Answer (non-streaming) ─────────────────────────────────────────────────────
def answer(query: str, top_k: int = 5) -> dict:
    # Check cache
    query_vec = model.encode([query])[0]
    cached    = cache_lookup(query_vec)
    if cached:
        return {**cached, "cached": True}

    # Run pipeline
    reranked = run_pipeline(query, top_k=top_k)

    context = "\n\n---\n\n".join(
        f"[{r['source']}]\n{r['text']}" for r in reranked
    )

    prompt = f"""Using these passages from the Apostolic Fathers, answer the question.

PASSAGES:
{context}

QUESTION: {query}

ANSWER:"""

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config={"system_instruction": SYSTEM_PROMPT}
    )

    result = {
        "query":   query,
        "answer":  response.text,
        "sources": reranked,
        "cached":  False,
    }
    cache_store(query_vec, result)
    return result