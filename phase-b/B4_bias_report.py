"""
B4 — Bias Observations Report.
"""
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "phase-b")


def main():
    pair_path = os.path.join(OUT_DIR, "pairwise_results.csv")
    if not os.path.exists(pair_path):
        print("ERROR: phase-b/pairwise_results.csv not found. Run B1 first.")
        sys.exit(1)

    df = pd.read_csv(pair_path)

    # ── Bias 1: Position bias ────────────────────────────────────────────────
    run1_a = (df["run1_winner"] == "A").sum()
    total = len(df)
    pos_rate = run1_a / total if total else 0

    # ── Bias 2: Length bias ──────────────────────────────────────────────────
    df["len_a"] = df["answer_a"].astype(str).str.len()
    df["len_b"] = df["answer_b"].astype(str).str.len()
    df["len_diff"] = df["len_b"] - df["len_a"]
    b_longer = (df["len_diff"] > 0).sum()
    b_wins_longer = ((df["winner_after_swap"] == "B") & (df["len_diff"] > 0)).sum()
    len_rate = b_wins_longer / b_longer if b_longer else 0

    # ── Chart ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["A wins first", "B wins first"], [run1_a, total - run1_a], color=["#4C8BF5", "#EA4335"])
    axes[0].axhline(total / 2, color="gray", linestyle="--", label="Expected (no bias)")
    axes[0].set_title("Position Bias: Run-1 Winners")
    axes[0].legend()

    axes[1].bar(["B wins\n(when longer)", "B loses\n(when longer)"], [b_wins_longer, b_longer - b_wins_longer], color=["#34A853", "#FBBC04"])
    axes[1].set_title("Length Bias: B wins when longer")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "bias_chart.png"), dpi=100)
    print("Saved phase-b/bias_chart.png")

    # ── Markdown report ──────────────────────────────────────────────────────
    with open(os.path.join(OUT_DIR, "judge_bias_report.md"), "w", encoding="utf-8") as f:
        f.write("# LLM-as-Judge Bias Observations Report\n\n")
        f.write("## 1. Position Bias\n\n")
        f.write(f"- A wins as first-listed: **{run1_a}/{total} = {pos_rate:.1%}**\n")
        f.write(f"- Expected ~50% if no bias\n")
        if pos_rate > 0.55:
            f.write("- **Conclusion:** Significant position bias detected (A favoured when listed first)\n\n")
        else:
            f.write("- **Conclusion:** No significant position bias\n\n")

        f.write("## 2. Length Bias\n\n")
        f.write(f"- B wins when longer: **{b_wins_longer}/{b_longer} = {len_rate:.1%}**\n")
        if len_rate > 0.6:
            f.write("- **Conclusion:** Length bias detected — judge prefers longer answers\n\n")
        else:
            f.write("- **Conclusion:** No significant length bias\n\n")

        f.write("## Mitigation Strategies\n\n")
        f.write("| Bias | Strategy Applied |\n")
        f.write("|---|---|\n")
        f.write("| Position bias | Swap-and-average (run each pair in both orders) |\n")
        f.write("| Length bias | Add explicit prompt instruction to penalise verbosity |\n")
        f.write("| Style bias | Use rubric scoring instead of holistic comparison |\n\n")
        f.write("![Bias Chart](bias_chart.png)\n")

    print("Saved phase-b/judge_bias_report.md")


if __name__ == "__main__":
    main()
