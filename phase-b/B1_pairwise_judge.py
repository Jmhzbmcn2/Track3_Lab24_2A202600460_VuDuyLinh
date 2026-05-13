"""
B1 — Pairwise LLM-as-Judge with swap-and-average for position-bias mitigation.
Compares RAG answers vs. ground truth baseline using Groq.
"""
import os, sys, json
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

client = Groq()
JUDGE_SYSTEM = (
    "You are an impartial evaluator. Compare two answers to the same question.\n"
    "Rate based on: factual accuracy, relevance, conciseness.\n"
    'Output JSON only: { "winner": "A" or "B" or "tie", "reason": "..." }'
)

def parse_judge(text: str) -> dict:
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception:
        return {"winner": "tie", "reason": "parse error"}


def judge_once(question, ans_a, ans_b) -> dict:
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": (
                f"Question: {question}\n"
                f"Answer A: {ans_a}\n"
                f"Answer B: {ans_b}"
            )},
        ],
        temperature=0,
        max_completion_tokens=200,
    )
    return parse_judge(resp.choices[0].message.content)


def pairwise_judge_with_swap(question, ans1, ans2):
    r1 = judge_once(question, ans1, ans2)          # A=ans1, B=ans2
    r2_raw = judge_once(question, ans2, ans1)      # A=ans2, B=ans1 → flip
    r2 = dict(r2_raw)
    if r2.get("winner") == "A":
        r2["winner"] = "B"
    elif r2.get("winner") == "B":
        r2["winner"] = "A"

    if r1.get("winner") == r2.get("winner"):
        final = r1.get("winner", "tie")
    else:
        final = "tie"
    return final, r1.get("winner", "tie"), r2.get("winner", "tie")


def main():
    csv_path = os.path.join(ROOT, "phase-a", "ragas_results.csv")
    if not os.path.exists(csv_path):
        print("ERROR: phase-a/ragas_results.csv not found. Run A2 first.")
        sys.exit(1)

    df = pd.read_csv(csv_path).head(30)
    testset = pd.read_csv(os.path.join(ROOT, "phase-a", "testset_v1.csv")).head(30)

    records = []
    print(f"Running pairwise judge on {len(df)} questions...")
    for i in range(len(df)):
        q  = str(testset.iloc[i]["question"])
        a1 = str(df.iloc[i]["answer"])           # RAG answer
        a2 = str(testset.iloc[i]["ground_truth"])  # Ground truth (baseline)

        final, run1, run2 = pairwise_judge_with_swap(q, a1, a2)
        records.append({
            "question": q,
            "answer_a": a1,
            "answer_b": a2,
            "winner_after_swap": final,
            "run1_winner": run1,
            "run2_winner": run2,
        })
        print(f"  [{i+1}/30] {final}")

    out = pd.DataFrame(records)
    out.to_csv(os.path.join(ROOT, "phase-b", "pairwise_results.csv"), index=False)
    print("Saved phase-b/pairwise_results.csv")


if __name__ == "__main__":
    main()
