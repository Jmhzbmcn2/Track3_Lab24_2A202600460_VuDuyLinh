# Lab 24 — Full Evaluation & Guardrail System Blueprint

## Section 1: SLO Definition

| Metric | Target | Alert Threshold | Severity |
|---|---|---|---|
| Faithfulness | ≥ 0.85 | < 0.80 for 30 min | P2 |
| Answer Relevancy | ≥ 0.80 | < 0.75 for 30 min | P2 |
| Context Precision | ≥ 0.70 | < 0.65 for 1h | P3 |
| Context Recall | ≥ 0.75 | < 0.70 for 1h | P3 |
| P95 Latency (with guardrails) | < 2.5s | > 3s for 5 min | P1 |
| Guardrail Detection Rate | ≥ 90% | < 85% | P2 |
| False Positive Rate | < 5% | > 10% | P2 |

## Section 2: Architecture Diagram

```mermaid
graph TD
A[User Input] --> B[L1: Input Guards]
B --> C{PII OK?}
C -->|Yes| D{Topic OK?}
C -->|No| Z[Refuse]
D -->|Yes| E[L2: RAG LLM]
D -->|No| Z
E --> F[L3: Llama Guard 3 API]
F -->|Safe| G[Response to User]
F -->|Unsafe| Z
G --> H[L4: Audit Log Async]
```

## Section 3: Alert Playbook

### Incident: Faithfulness drops < 0.80
**Severity:** P2  
**Detection:** Continuous eval alert  

**Likely causes:**
1. Retriever returning bad chunks (check Context Precision).
2. LLM prompt drift (check version).
3. Document corpus updated without re-index.

**Investigation steps:**
1. Check Context Precision score in the same timeframe — if also down, it's a retrieval issue.
2. Check prompt version — diff vs last week.
3. Check document update log.

**Resolution:**
- If retrieval issue: tune retriever or increase `top_k`.
- If prompt drift: rollback prompt.
- If corpus issue: re-run indexing pipeline.

### Incident: P95 Latency exceeds 3s
**Severity:** P1  
**Detection:** APM (e.g. Datadog) alert on endpoint latency.

**Likely causes:**
1. Groq API endpoint experiencing high load.
2. Groq guard classification rate limiting or slowness.
3. Thread exhaustion in Async pipeline.

**Investigation steps:**
1. Check layer-wise latency breakdowns (`L1`, `L2`, `L3` logs).
2. Identify which layer is causing the spike.

**Resolution:**
- If LLM API issue: switch to a fallback Groq model.
- If Async thread exhaustion: scale up instances or adjust concurrency limits.

### Incident: Guardrail False Positive Rate > 10%
**Severity:** P2  
**Detection:** Hourly sampling of blocked requests.

**Likely causes:**
1. Topic Guard threshold too high.
2. Llama Guard 3 misinterpreting domain-specific terms as unsafe.

**Investigation steps:**
1. Review `audit.log` for rejected inputs/outputs.
2. Manually test rejected inputs to confirm if they are false positives.

**Resolution:**
- Adjust semantic similarity threshold in TopicGuard.
- Update Llama Guard custom prompt or fine-tune.

## Section 4: Cost Analysis

**## Monthly Cost Estimate (assumption: 100k queries/month)**

| Component | Unit Cost | Volume | Monthly Cost |
|---|---|---|---|
| RAG generation (GPT-4o-mini) | $0.001/q | 100k | $100 |
| RAGAS continuous eval (1% sample) | $0.01/q | 1k | $10 |
| LLM Judge (T2 tier) | $0.001/q | 10k | $10 |
| LLM Judge (T3 tier, GPT-4) | $0.05/q | 1k | $50 |
| Presidio (self-hosted) | - | 100k | $0 |
| Groq guard classification | $0.001/q | 100k | $100 |
| **Total** | | | **$270** |

**## Cost optimization opportunities**
- Use Groq prompt-based classification unless a dedicated safety model is added later.
- Further tune sampling rate of Ragas to <1% if confidence is consistently high.
