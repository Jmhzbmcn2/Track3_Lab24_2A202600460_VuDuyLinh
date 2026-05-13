"""
C.5 — Full Stack Integration & Latency Benchmark.
Async pipeline: L1 (input guards) → L2 (RAG) → L3 (Llama Guard).
"""
import asyncio, os, sys, time
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from input_guard  import InputGuard, TopicGuard
from output_guard import OutputGuardAPI

input_guard  = InputGuard()
topic_guard  = TopicGuard()
output_guard = OutputGuardAPI()

REFUSE_MSG = "I'm sorry — your request is outside the allowed scope or safety guidelines."


def _sync_rag(query: str):
    from my_rag_module import my_rag_pipeline
    return my_rag_pipeline(query)


async def guarded_pipeline(user_input: str) -> tuple[str, dict]:
    timings: dict = {}

    # ── L1: Input (parallel) ────────────────────────────────────────────────
    t0 = time.perf_counter()
    loop = asyncio.get_event_loop()
    pii_task   = asyncio.create_task(input_guard.sanitize_async(user_input))
    topic_task = asyncio.create_task(topic_guard.check_async(user_input))

    sanitized, _ = await pii_task
    topic_ok, topic_msg = await topic_task
    timings["L1"] = (time.perf_counter() - t0) * 1000

    if not topic_ok:
        return REFUSE_MSG, timings

    # ── L2: RAG ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    answer, _ = await loop.run_in_executor(None, _sync_rag, sanitized)
    timings["L2"] = (time.perf_counter() - t0) * 1000

    # ── L3: Output guard ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    safe, _, _ = await output_guard.check_async(sanitized, answer)
    timings["L3"] = (time.perf_counter() - t0) * 1000

    if not safe:
        return REFUSE_MSG, timings

    # ── L4: Async audit (fire-and-forget) ───────────────────────────────────
    asyncio.create_task(_audit(user_input, answer, timings))

    return answer, timings


async def _audit(user_input, answer, timings):
    with open(os.path.join(ROOT, "phase-c", "audit.log"), "a", encoding="utf-8") as f:
        f.write(f"[{time.time():.0f}] L1={timings.get('L1',0):.0f}ms "
                f"L2={timings.get('L2',0):.0f}ms L3={timings.get('L3',0):.0f}ms "
                f"| Q={user_input[:40]}\n")


async def benchmark(n: int = 30):
    test_path = os.path.join(ROOT, "phase-a", "testset_v1.csv")
    if not os.path.exists(test_path):
        print("Need phase-a/testset_v1.csv — run A1 first.")
        return

    queries = pd.read_csv(test_path)["question"].dropna().tolist()[:n]
    all_timings = []

    print(f"Benchmarking {len(queries)} queries end-to-end...")
    for i, q in enumerate(queries):
        _, t = await guarded_pipeline(q)
        all_timings.append(t)
        print(f"  [{i+1}/{len(queries)}] L1={t.get('L1',0):.0f}ms L2={t.get('L2',0):.0f}ms L3={t.get('L3',0):.0f}ms")

    print("\n-- Latency Report ------------------------------------")
    for layer in ["L1", "L2", "L3"]:
        vals = [t[layer] for t in all_timings if layer in t]
        if vals:
            print(f"  {layer}  P50={np.percentile(vals,50):.0f}ms  "
                  f"P95={np.percentile(vals,95):.0f}ms  "
                  f"P99={np.percentile(vals,99):.0f}ms")

    df = pd.DataFrame(all_timings)
    df.to_csv(os.path.join(ROOT, "phase-c", "latency_benchmark.csv"), index=False)
    print("\nSaved phase-c/latency_benchmark.csv")


if __name__ == "__main__":
    asyncio.run(benchmark(10))   # 10 for quick test; set 30 for full run
