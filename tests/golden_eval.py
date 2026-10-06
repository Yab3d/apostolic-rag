"""
golden_eval.py — measure retrieval quality on known Q&A pairs.

Run:  python tests/golden_eval.py
Pass: all Recall@5 scores above 0.6
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag import run_pipeline

# ── Golden pairs ──────────────────────────────────────────────────────────────
# Each entry: query + the writing slug that MUST appear in top-5 results.
GOLDEN = [
    {
        "query":           "What did Ignatius say about submitting to the bishop?",
        "expected_writing": "ignatius-ephesians",
    },
    {
        "query":           "What does the Didache say about baptism?",
        "expected_writing": "didache",
    },
    {
        "query":           "How did Polycarp face his martyrdom?",
        "expected_writing": "martyrdom-polycarp",
    },
    {
        "query":           "What does Clement say about humility and order?",
        "expected_writing": "first-clement",
    },
    {
        "query":           "What does the Epistle to Diognetus say about Christians in the world?",
        "expected_writing": "epistle-diognetus",
    },
    {
        "query":           "What did Barnabas say about the two ways?",
        "expected_writing": "epistle-barnabas",
    },
    {
        "query":           "What does Hermas say about repentance?",
        "expected_writing": "shepherd-of-hermas",
    },
    {
        "query":           "What are the fragments of Papias about the millennium?",
        "expected_writing": "papias-oracles",
    },
]

# ── Evaluation ────────────────────────────────────────────────────────────────
def recall_at_k(results: list[dict], expected_writing: str, k: int = 5) -> float:
    writings_in_top_k = {r["writing"] for r in results[:k]}
    return 1.0 if expected_writing in writings_in_top_k else 0.0

def run_eval():
    print("=" * 60)
    print("GOLDEN DATASET EVALUATION")
    print("=" * 60)

    scores = []
    for pair in GOLDEN:
        results = run_pipeline(pair["query"], top_k=5)
        score   = recall_at_k(results, pair["expected_writing"])
        scores.append(score)
        status = "✅ PASS" if score == 1.0 else "❌ FAIL"
        top_writings = [r["writing"] for r in results]
        print(f"\n{status} | {pair['query'][:55]}")
        print(f"       Expected: {pair['expected_writing']}")
        print(f"       Got:      {top_writings}")

    recall = sum(scores) / len(scores)
    print("\n" + "=" * 60)
    print(f"Recall@5: {recall:.2f}  ({int(sum(scores))}/{len(scores)} passed)")
    print("=" * 60)

    if recall < 0.6:
        print("\n⚠️  Below 0.6 threshold — check retrieval or chunking.")
        sys.exit(1)
    else:
        print("\n🎉 Passed threshold.")
        sys.exit(0)

if __name__ == "__main__":
    run_eval()