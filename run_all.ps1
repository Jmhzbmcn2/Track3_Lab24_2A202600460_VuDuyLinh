
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   Lab 24 — Full Pipeline Runner" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

function Run-Step($label, $script) {
    Write-Host "`n>> $label" -ForegroundColor Yellow
    python $script
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [WARNING] $label exited with code $LASTEXITCODE — continuing..." -ForegroundColor Red
    } else {
        Write-Host "  [OK] $label done" -ForegroundColor Green
    }
}

# Phase A
# Run-Step "A1 — Generate Test Set" "phase-a/A1_generate_testset.py"
Run-Step "A2 — RAGAS Evaluation"  "phase-a/A2_run_ragas.py"
Run-Step "A3 — Failure Analysis"  "phase-a/A3_analyze_failures.py"

# Phase B
Run-Step "B1 — Pairwise Judge"    "phase-b/B1_pairwise_judge.py"
Run-Step "B2 — Absolute Scoring"  "phase-b/B2_absolute_score.py"
Run-Step "B3 — Cohen's Kappa"     "phase-b/B3_cohens_kappa.py"
Run-Step "B4 — Bias Report"       "phase-b/B4_bias_report.py"

# Phase C
Run-Step "C1 — PII Guardrail"            "phase-c/input_guard.py"
Run-Step "C3 — Adversarial Testing"      "phase-c/C3_adversarial_testing.py"
Run-Step "C4 — Llama Guard 3"            "phase-c/output_guard.py"
Run-Step "C5 — Full Stack Benchmark"     "phase-c/full_pipeline.py"

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "   All phases complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
