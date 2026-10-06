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
from rag import answer, retrieve, run_pipeline, cache_lookup, cache_store, model, client, SYSTEM_PROMPT

app = FastAPI(title="Apostolic Fathers RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request models ─────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    writing: Optional[str] = None

class FeedbackRequest(BaseModel):
    query: str
    answer: str
    rating: int          # 1 = thumbs up, -1 = thumbs down
    comment: Optional[str] = None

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
    """Main Q&A endpoint — returns answer + source citations."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        result = answer(req.query, top_k=req.top_k)
        return {
            "query":   result["query"],
            "answer":  result["answer"],
            "cached":  result.get("cached", False),
            "sources": [
                {
                    "writing":       s["writing"],
                    "writing_name":  s["writing_name"],
                    "chapter":       s["chapter"],
                    "chapter_label": s["chapter_label"],
                    "source":        s["source"],
                    "score":         round(s.get("rerank_score", s["score"]), 4),
                    "excerpt":       s["text"][:300] + "..." if len(s["text"]) > 300 else s["text"],
                }
                for s in result["sources"]
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-stream")
async def ask_stream(req: QueryRequest):
    """Streaming Q&A — server-sent events."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    async def event_generator():
        try:
            query_vec = model.encode([req.query])[0]

            # Cache check
            cached = cache_lookup(query_vec)
            if cached:
                sources_payload = json.dumps([
                    {
                        "writing":       s["writing"],
                        "writing_name":  s["writing_name"],
                        "chapter":       s["chapter"],
                        "chapter_label": s["chapter_label"],
                        "source":        s["source"],
                        "score":         round(s.get("rerank_score", s["score"]), 4),
                        "excerpt":       s["text"][:300] + "..." if len(s["text"]) > 300 else s["text"],
                    }
                    for s in cached["sources"]
                ])
                yield f"data: {json.dumps({'type': 'sources', 'sources': json.loads(sources_payload)})}\n\n"
                for char in cached["answer"]:
                    yield f"data: {json.dumps({'type': 'token', 'token': char})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'cached': True})}\n\n"
                return

            # Run pipeline
            sources = run_pipeline(req.query, top_k=req.top_k)

            sources_out = [
                {
                    "writing":       s["writing"],
                    "writing_name":  s["writing_name"],
                    "chapter":       s["chapter"],
                    "chapter_label": s["chapter_label"],
                    "source":        s["source"],
                    "score":         round(s.get("rerank_score", s["score"]), 4),
                    "excerpt":       s["text"][:300] + "..." if len(s["text"]) > 300 else s["text"],
                }
                for s in sources
            ]
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources_out})}\n\n"

            context = "\n\n---\n\n".join(
                f"[{r['source']}]\n{r['text']}" for r in sources
            )
            prompt = f"""Using ONLY these passages from the Apostolic Fathers, answer the question.
Cite every claim inline as [Writing Name, Chapter N].

PASSAGES:
{context}

QUESTION: {req.query}

ANSWER:"""

            full_answer = ""
            for chunk in client.models.generate_content_stream(
                model="gemini-3.6-flash",
                contents=prompt,
                config={"system_instruction": SYSTEM_PROMPT},
            ):
                token = chunk.text or ""
                full_answer += token
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            cache_store(query_vec, {
                "query":   req.query,
                "answer":  full_answer,
                "sources": sources,
            })
            yield f"data: {json.dumps({'type': 'done', 'cached': False})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/search")
def search(req: SearchRequest):
    """Pure retrieval — no LLM, just returns matching chunks."""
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
    """Return all chunks for a specific writing."""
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

@app.post("/feedback")
def feedback(req: FeedbackRequest):
    """
    Store thumbs up/down feedback for a query+answer pair.
    Appends to feedback.jsonl in the store folder for later review.
    """
    import os
    from pathlib import Path
    from datetime import datetime

    feedback_file = Path.home() / "Documents" / "llm" / "store" / "feedback.jsonl"
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "query":     req.query,
        "answer":    req.answer,
        "rating":    req.rating,
        "comment":   req.comment,
    }
    with open(feedback_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"status": "ok", "message": "Feedback recorded. Thank you."}