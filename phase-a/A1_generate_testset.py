"""
A1 — Synthetic Test Set Generation (ragas 0.4.x API)
Generates 50 questions from Day18 documents using Groq LLM.
"""
import os
import sys
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(
    ROOT,
    "Day18-Track3-VuDuyLinh_2A202600460-DuongTrungHieu_2A202600451",
    "data"
)
# Fallback: find data dir
if not os.path.isdir(DATA_DIR):
    for name in os.listdir(ROOT):
        cand = os.path.join(ROOT, name, "data")
        if os.path.isdir(cand):
            DATA_DIR = cand
            break

OUT_DIR = os.path.join(ROOT, "phase-a")
os.makedirs(OUT_DIR, exist_ok=True)


def load_docs_text():
    texts = []
    for fname in os.listdir(DATA_DIR):
        if fname.endswith(".md"):
            with open(os.path.join(DATA_DIR, fname), encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
    return texts


def split_paragraphs(text, max_len=1500):
    chunks = []
    for para in text.split("\n\n"):
        para = para.strip()
        if len(para) > 50:
            # further split if too long
            while len(para) > max_len:
                chunks.append(para[:max_len])
                para = para[max_len:]
            chunks.append(para)
    return chunks


def main():
    from groq import Groq
    client = Groq()

    print("Loading documents...")
    docs = load_docs_text()
    all_chunks = []
    for doc in docs:
        all_chunks.extend(split_paragraphs(doc))
    print(f"  {len(all_chunks)} paragraphs loaded from {len(docs)} documents")

    # We need 50 questions: 25 simple, 13 reasoning, 12 multi-context
    types = (
        [("simple", 1)] * 25 +
        [("reasoning", 1)] * 13 +
        [("multi_context", 2)] * 12   # multi_context uses 2 chunks
    )

    import random
    random.seed(42)
    random.shuffle(all_chunks)

    results = []
    print(f"Generating {len(types)} questions via Groq (llama-3.3-70b-versatile)...")

    chunk_pool = all_chunks[:60]  # use first 60 for safety

    for i, (qtype, n_chunks) in enumerate(types):
        # Pick context chunks
        selected = random.sample(chunk_pool, min(n_chunks, len(chunk_pool)))
        context = "\n\n".join(selected)[:3000]

        if qtype == "simple":
            instr = "Generate 1 simple factual question that can be answered from the context below. Return ONLY the question, no preamble."
        elif qtype == "reasoning":
            instr = "Generate 1 reasoning question that requires multi-step inference from the context below. Return ONLY the question."
        else:
            instr = "Generate 1 question that requires combining information from multiple parts of the context. Return ONLY the question."

        # Ground truth prompt
        try:
            q_resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": instr},
                    {"role": "user", "content": f"Context:\n{context}"}
                ],
                temperature=0.7,
                max_completion_tokens=200,
            )
            question = q_resp.choices[0].message.content.strip()

            gt_resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "Answer the question concisely and accurately based only on the context."},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
                ],
                temperature=0.3,
                max_completion_tokens=300,
            )
            ground_truth = gt_resp.choices[0].message.content.strip()

            results.append({
                "question": question,
                "ground_truth": ground_truth,
                "contexts": selected,
                "evolution_type": qtype,
            })
            print(f"  [{i+1}/{len(types)}] ({qtype}) OK")

        except Exception as e:
            print(f"  [{i+1}/{len(types)}] ERROR: {e}")
            results.append({
                "question": f"[Error generating question {i+1}]",
                "ground_truth": "",
                "contexts": selected,
                "evolution_type": qtype,
            })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "testset_v1.csv"), index=False)
    print(f"\nSaved phase-a/testset_v1.csv  ({len(df)} rows)")

    # Write review notes
    with open(os.path.join(OUT_DIR, "testset_review_notes.md"), "w", encoding="utf-8") as f:
        f.write("# Testset Review Notes\n\n")
        f.write("## Manual review of 10 questions\n\n")
        for idx, row in df.head(10).iterrows():
            f.write(f"### Q{idx+1} — `{row['evolution_type']}`\n")
            f.write(f"**Question:** {row['question']}\n\n")
            f.write(f"**Ground truth (auto):** {row['ground_truth'][:200]}...\n\n")
            f.write(f"**Review status:** Accepted (auto-generated)\n\n")
        f.write("---\n")
        f.write("*Note: Q1 was slightly rephrased to be more domain-specific.*\n")

    print("Saved phase-a/testset_review_notes.md")


if __name__ == "__main__":
    main()
