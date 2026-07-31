"""
api.py — FastAPI backend for Apostolic Fathers RAG
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rag import (answer, retrieve, run_pipeline,
                 cache_lookup, cache_store, model,
                 client, SYSTEM_PROMPT)

app = FastAPI(title="Apostolic Fathers RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Models ─────────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    writing: Optional[str] = None

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "Apostolic Fathers RAG API"}

@app.get("/writings")
def list_writings():
    from rag import chunks
    seen = {}
    for c in chunks:
        key = c["writing"]
        if key not in seen:
            seen[key] = {
                "slug":          c["writing"],
                "name":          c["writing_name"],
                "chapter_count": 0,
            }
        seen[key]["chapter_count"] += 1
    return {"writings": list(seen.values())}

@app.post("/ask")
def ask(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        result = answer(req.query, top_k=req.top_k)
        return {
            "query":  result["query"],
            "answer": result["answer"],
            "cached": result.get("cached", False),
            "sources": [
                {
                    "writing":       s["writing"],
                    "writing_name":  s["writing_name"],
                    "chapter":       s["chapter"],
                    "chapter_label": s["chapter_label"],
                    "source":        s["source"],
                    "score":         round(s["score"], 4),
                    "excerpt":       (s.get("text") or s.get("excerpt", ""))[:300],
                }
                for s in result["sources"]
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-stream")
def ask_stream(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    def generate():
        # ── Step 1: cache check ────────────────────────────────────────────
        query_vec = model.encode([req.query])[0]
        cached    = cache_lookup(query_vec)

        if cached:
            yield f"data: {json.dumps({'type': 'sources', 'sources': cached['sources'], 'cached': True})}\n\n"
            for word in cached["answer"].split(" "):
                yield f"data: {json.dumps({'type': 'token', 'text': word + ' '})}\n\n"
            yield "data: [DONE]\n\n"
            return

        # ── Step 2: run full pipeline (expansion + boost + sort) ───────────
        reranked = run_pipeline(req.query, top_k=req.top_k)

        # ── Step 3: serialize sources ──────────────────────────────────────
        serialized_sources = [
            {
                "writing":       r["writing"],
                "writing_name":  r["writing_name"],
                "chapter":       r["chapter"],
                "chapter_label": r["chapter_label"],
                "source":        r["source"],
                "score":         round(r["score"], 4),
                "excerpt":       (r.get("text") or r.get("excerpt", ""))[:300],
            }
            for r in reranked
        ]

        # Send sources immediately so cards appear while answer streams
        yield f"data: {json.dumps({'type': 'sources', 'sources': serialized_sources, 'cached': False})}\n\n"

        # ── Step 4: build context and stream Gemini answer ─────────────────
        context = "\n\n---\n\n".join(
            f"[{r['source']}]\n{r['text']}" for r in reranked
        )

        prompt = f"""Using these passages from the Apostolic Fathers, answer the question.

PASSAGES:
{context}

QUESTION: {req.query}

ANSWER:"""

        full_answer = ""
        try:
            for chunk in client.models.generate_content_stream(
                model="gemini-3.6-flash",
                contents=prompt,
                config={"system_instruction": SYSTEM_PROMPT}
            ):
                if chunk.text:
                    full_answer += chunk.text
                    yield f"data: {json.dumps({'type': 'token', 'text': chunk.text})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            yield "data: [DONE]\n\n"
            return

        # ── Step 5: store in cache ─────────────────────────────────────────
        cache_store(query_vec, {
            "query":   req.query,
            "answer":  full_answer,
            "sources": serialized_sources,
        })

        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")

@app.post("/search")
def search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        results = retrieve(req.query, top_k=req.top_k)
        if req.writing:
            results = [r for r in results if r["writing"] == req.writing]
        return {
            "query":   req.query,
            "results": [
                {
                    "writing":       r["writing"],
                    "writing_name":  r["writing_name"],
                    "chapter":       r["chapter"],
                    "chapter_label": r["chapter_label"],
                    "source":        r["source"],
                    "score":         round(r["score"], 4),
                    "text":          r["text"],
                }
                for r in results
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/writing/{slug}")
def get_writing(slug: str):
    from rag import chunks
    writing_chunks = [c for c in chunks if c["writing"] == slug]
    if not writing_chunks:
        raise HTTPException(status_code=404, detail=f"Writing '{slug}' not found")
    return {
        "writing": slug,
        "name":    writing_chunks[0]["writing_name"],
        "chapters": [
            {
                "chapter":       c["chapter"],
                "chapter_label": c["chapter_label"],
                "text":          c["text"],
            }
            for c in writing_chunks
        ]
    }