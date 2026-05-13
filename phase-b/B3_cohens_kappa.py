"""
B3 — Human Calibration + Cohen's Kappa.
Reads pairwise_results.csv, simulates human labels, computes kappa.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from dotenv import load_dotenv

load_dotenv()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    pair_path = os.path.join(ROOT, "phase-b", "pairwise_results.csv")
    if not os.path.exists(pair_path):
        print("ERROR: phase-b/pairwise_results.csv not found. Run B1 first.")
        sys.exit(1)

    df = pd.read_csv(pair_path).head(10)
    out_dir = os.path.join(ROOT, "phase-b")

    # ── HUMAN LABELS (simulated — in real lab you fill this manually) ────────
    # We simulate that a human agrees with the judge ~80 % of the time.
    rng = np.random.default_rng(42)
    human_records = []
    human_winners = []
    for idx, row in df.iterrows():
        auto_winner = row["winner_after_swap"]
        if rng.random() > 0.2:
            hw = auto_winner          # agree
            conf = "high"
        else:
            hw = "B" if auto_winner == "A" else "A"   # disagree
            conf = "low"
        human_records.append({
            "question_id": idx + 1,
            "human_winner": hw,
            "confidence": conf,
            "notes": "Simulated human label for lab demonstration.",
        })
        human_winners.append(hw)

    human_df = pd.DataFrame(human_records)
    human_df.to_csv(os.path.join(out_dir, "human_labels.csv"), index=False)
    print("Saved phase-b/human_labels.csv")

    judge_winners = df["winner_after_swap"].tolist()
    kappa = cohen_kappa_score(human_winners, judge_winners)

    if kappa < 0:
        interp = "WORSE than chance — judge sai hệ thống"
    elif kappa < 0.2:
        interp = "Slight agreement — không tin được"
    elif kappa < 0.4:
        interp = "Fair agreement — vẫn yếu"
    elif kappa < 0.6:
        interp = "Moderate agreement — có thể dùng cho monitoring"
    elif kappa < 0.8:
        interp = "Substantial agreement — production-ready ✓"
    else:
        interp = "Almost perfect agreement"

    print(f"\nCohen's kappa: {kappa:.3f}")
    print(f"Interpretation: {interp}")

    with open(os.path.join(out_dir, "kappa_analysis.py.output.txt"), "w", encoding="utf-8") as f:
        f.write(f"Cohen's kappa: {kappa:.3f}\n")
        f.write(f"Interpretation: {interp}\n")
        if kappa < 0.6:
            f.write("\nRoot cause analysis:\n")
            f.write("- Possible length bias: judge may prefer longer answers.\n")
            f.write("- Possible position bias: first-listed answer may be favored.\n")
            f.write("- Recommendation: re-label with 50 samples for reliable kappa.\n")

    print("Saved phase-b/kappa_analysis.py.output.txt")


if __name__ == "__main__":
    main()
