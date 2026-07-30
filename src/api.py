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
from rag import answer, retrieve, client, SYSTEM_PROMPT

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
            "query":   result["query"],
            "answer":  result["answer"],
            "sources": [
                {
                    "writing":       s["writing"],
                    "writing_name":  s["writing_name"],
                    "chapter":       s["chapter"],
                    "chapter_label": s["chapter_label"],
                    "source":        s["source"],
                    "score":         round(s["score"], 4),
                    "excerpt":       s["text"][:300] + "..." if len(s["text"]) > 300 else s["text"],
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

    results = retrieve(req.query, top_k=req.top_k)

    context = "\n\n---\n\n".join(
        f"[{r['source']}]\n{r['text']}" for r in results
    )

    prompt = f"""Using these passages from the Apostolic Fathers, answer the question.

PASSAGES:
{context}

QUESTION: {req.query}

ANSWER:"""

    # Serialize sources the same shape the frontend expects
    serialized_sources = [
        {
            "writing":       r["writing"],
            "writing_name":  r["writing_name"],
            "chapter":       r["chapter"],
            "chapter_label": r["chapter_label"],
            "source":        r["source"],
            "score":         round(r["score"], 4),
            "excerpt":       r["text"][:300] + "..." if len(r["text"]) > 300 else r["text"],
        }
        for r in results
    ]

    def generate():
        # Send sources first so citation cards appear immediately
        yield f"data: {json.dumps({'type': 'sources', 'sources': serialized_sources})}\n\n"

        try:
            for chunk in client.models.generate_content_stream(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"system_instruction": SYSTEM_PROMPT}
            ):
                if chunk.text:
                    yield f"data: {json.dumps({'type': 'token', 'text': chunk.text})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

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