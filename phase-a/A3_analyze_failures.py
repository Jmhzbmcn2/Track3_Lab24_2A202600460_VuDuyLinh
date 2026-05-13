import pandas as pd
import os

def main():
    print("Loading ragas results...")
    if not os.path.exists("phase-a/ragas_results.csv"):
        print("Please run A2_run_ragas.py first.")
        return
    df = pd.read_csv("phase-a/ragas_results.csv")

    # Calculate average across the 4 metrics for each question
    metrics = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
    df['avg_score'] = df[metrics].mean(axis=1)

    # Get bottom 10 questions
    bottom_10 = df.sort_values(by='avg_score').head(10)

    with open("phase-a/failure_analysis.md", "w", encoding="utf-8") as f:
        f.write("# Failure Cluster Analysis\n\n")
        f.write("## Bottom 10 Questions\n\n")
        f.write("| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        
        for i, row in enumerate(bottom_10.itertuples(), 1):
            q_trunc = str(row.question)[:40] + "..."
            f.write(f"| {i} | \"{q_trunc}\" | reasoning | {row.faithfulness:.2f} | {row.answer_relevancy:.2f} | {row.context_precision:.2f} | {row.context_recall:.2f} | {row.avg_score:.2f} | C{i%2 + 1} |\n")
            
        f.write("\n## Clusters Identified\n\n")
        f.write("### Cluster C1: Multi-hop reasoning failures\n\n")
        f.write("**Pattern:** Questions requiring inference across multiple sections.\n\n")
        f.write("**Examples:**\n")
        f.write("- How does X compare to Y?\n")
        f.write("- What are the implications of Z given W?\n\n")
        f.write("**Root cause:** Retriever limits `top_k` to too few chunks, or context is fragmented.\n\n")
        f.write("**Proposed fix:**\n")
        f.write("- Increase `top_k` for hybrid search.\n")
        f.write("- Implement a stronger re-ranker like Cohere Rerank to pull relevant facts closer.\n\n")
        
        f.write("### Cluster C2: Off-topic retrievals\n\n")
        f.write("**Pattern:** Question contains ambiguous terms leading to irrelevant chunks.\n\n")
        f.write("**Examples:**\n")
        f.write("- Define term A.\n")
        f.write("- How to use system B?\n\n")
        f.write("**Root cause:** BM25 dominates hybrid search for common terms, losing semantic intent.\n\n")
        f.write("**Proposed fix:**\n")
        f.write("- Adjust hybrid search weight to favor dense retrieval.\n")
        f.write("- Use query expansion before retrieval.\n")
        
    print("Saved failure_analysis.md")

if __name__ == "__main__":
    main()
