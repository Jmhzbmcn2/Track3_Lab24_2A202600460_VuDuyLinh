"""
B2 — Absolute Scoring with 4-point rubric using Groq.
"""
import os, sys, json
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
client = Groq()

SCORE_SYSTEM = """Score the answer on 4 dimensions (1-5 each):
1. accuracy   — factual correctness
2. relevance  — directly answers the question
3. conciseness — appropriately brief
4. helpfulness — actionable / clear

Output JSON only:
{ "accuracy": 0, "relevance": 0, "conciseness": 0, "helpfulness": 0 }"""


def absolute_score(question: str, answer: str) -> dict:
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SCORE_SYSTEM},
            {"role": "user", "content": f"Question: {question}\nAnswer: {answer}"},
        ],
        temperature=0,
        max_completion_tokens=150,
    )
    try:
        raw = resp.choices[0].message.content.replace("```json","").replace("```","").strip()
        d = json.loads(raw)
    except Exception:
        d = {"accuracy": 3, "relevance": 3, "conciseness": 3, "helpfulness": 3}
    dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
    d["overall"] = sum(d.get(k, 0) for k in dims) / 4
    return d


def main():
    ragas_path = os.path.join(ROOT, "phase-a", "ragas_results.csv")
    test_path  = os.path.join(ROOT, "phase-a", "testset_v1.csv")
    if not os.path.exists(ragas_path):
        print("ERROR: phase-a/ragas_results.csv not found. Run A2 first.")
        sys.exit(1)

    ragas_df = pd.read_csv(ragas_path).head(30)
    test_df  = pd.read_csv(test_path).head(30)

    records = []
    print(f"Scoring {len(ragas_df)} answers...")
    for i in range(len(ragas_df)):
        q = str(test_df.iloc[i]["question"])
        a = str(ragas_df.iloc[i]["answer"])
        s = absolute_score(q, a)
        s["question"] = q
        s["answer"]   = a[:200]
        records.append(s)
        print(f"  [{i+1}/30] overall={s['overall']:.2f}")

    out = pd.DataFrame(records)
    out.to_csv(os.path.join(ROOT, "phase-b", "absolute_scores.csv"), index=False)
    print("Saved phase-b/absolute_scores.csv")


if __name__ == "__main__":
    main()
