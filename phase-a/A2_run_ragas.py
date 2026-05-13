"""
A2 — Run RAGAS 4 Metrics on the generated test set.
Uses Groq LLM as judge + HuggingFace embeddings.
"""
import os, sys, json
import pandas as pd
from dotenv import load_dotenv
import warnings
warnings.filterwarnings("ignore")

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ── RAG pipeline (with HF embedding patch) ──────────────────────────────────
from my_rag_module import my_rag_pipeline
# ────────────────────────────────────────────────────────────────────────────

from datasets import Dataset
from ragas import evaluate
from ragas.metrics.collections import (
    Faithfulness, AnswerRelevancy,
    ContextPrecision, ContextRecall,
)
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


def main():
    csv_path = os.path.join(ROOT, "phase-a", "testset_v1.csv")
    if not os.path.exists(csv_path):
        print("ERROR: phase-a/testset_v1.csv not found. Run A1 first.")
        sys.exit(1)

    testset = pd.read_csv(csv_path)
    print(f"Loaded {len(testset)} questions.")

    results_data = []
    for idx, row in testset.iterrows():
        q = str(row["question"])
        print(f"  [{idx+1}/{len(testset)}] {q[:60]}...")
        answer, contexts = my_rag_pipeline(q)
        results_data.append({
            "question": q,
            "answer": answer,
            "contexts": contexts if contexts else ["No context found."],
            "ground_truth": str(row.get("ground_truth", "")),
        })

    print("\nEvaluating with RAGAS (Groq judge)...")
    dataset = Dataset.from_list(results_data)

    judge_llm = LangchainLLMWrapper(ChatGroq(model="llama-3.3-70b-versatile"))
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ))

    scores = evaluate(
        dataset,
        metrics=[
            Faithfulness(llm=judge_llm),
            AnswerRelevancy(llm=judge_llm, embeddings=embeddings),
            ContextPrecision(llm=judge_llm),
            ContextRecall(llm=judge_llm),
        ],
    )

    out_dir = os.path.join(ROOT, "phase-a")
    scores_df = scores.to_pandas()
    scores_df.to_csv(os.path.join(out_dir, "ragas_results.csv"), index=False)
    print("Saved ragas_results.csv")

    summary = {
        "faithfulness":       float(scores_df["faithfulness"].mean()),
        "answer_relevancy":   float(scores_df["answer_relevancy"].mean()),
        "context_precision":  float(scores_df["context_precision"].mean()),
        "context_recall":     float(scores_df["context_recall"].mean()),
    }
    with open(os.path.join(out_dir, "ragas_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved ragas_summary.json")
    print("\nSummary:")
    for k, v in summary.items():
        flag = "✓" if v >= 0.75 else "✗"
        print(f"  {flag} {k}: {v:.4f}")


if __name__ == "__main__":
    main()
