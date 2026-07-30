import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rag import ask

TEST_QUESTIONS = [
    {
        "question": "What did Ignatius teach about the role of bishops in the church?",
        "expected_writings": ["Ignatius"]
    },
    {
        "question": "What does the Didache say about baptism and fasting?",
        "expected_writings": ["Didache"]
    },
    {
        "question": "How did Polycarp face his martyrdom?",
        "expected_writings": ["Martyrdom of Polycarp"]
    },
    {
        "question": "What does First Clement say about humility and unity?",
        "expected_writings": ["First Clement"]
    },
    {
        "question": "What does the Epistle to Diognetus say about Christians in the world?",
        "expected_writings": ["Epistle to Diognetus"]
    },
]

def run_tests():
    print("="*60)
    print("APOSTOLIC FATHERS RAG — TEST SUITE")
    print("="*60)

    passed = 0
    failed = 0

    for i, test in enumerate(TEST_QUESTIONS):
        print(f"\nTEST {i+1}: {test['question']}")
        print("-"*60)

        result = ask(test["question"], top_k=5)

        # Check if expected writings appear in sources
        source_writings = " ".join([s["writing"] for s in result["sources"]])
        writing_found = any(
            expected in source_writings
            for expected in test["expected_writings"]
        )

        print(f"ANSWER:\n{result['answer'][:600]}...")
        print(f"\nSOURCES:")
        for s in result["sources"]:
            print(f"  [{s['citation']}] {s['writing']} ({s['score']})")

        if writing_found:
            print(f"\n✅ PASS — correct writing retrieved")
            passed += 1
        else:
            print(f"\n❌ FAIL — expected {test['expected_writings']} in sources")
            failed += 1

    print("\n" + "="*60)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(TEST_QUESTIONS)} tests")
    print("="*60)

if __name__ == "__main__":
    run_tests()
    