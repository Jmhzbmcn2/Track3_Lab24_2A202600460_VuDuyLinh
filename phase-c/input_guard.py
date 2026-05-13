"""
C.1 — Input Guardrail: PII Redaction
Presidio (EN NER) + Vietnamese custom regex.
"""
import re, time, asyncio, os, sys
import pandas as pd
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from dotenv import load_dotenv

load_dotenv()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VN_PII = {
    "CCCD":      r"\b\d{12}\b",
    "PHONE_VN":  r"(\+84|0)\d{9,10}",
    "TAX_CODE":  r"\b\d{10}(-\d{3})?\b",
    "EMAIL":     r"\b[\w.\-]+@[\w.\-]+\.\w{2,}\b",
}

# ── Topic Guard (Option 1 — embedding similarity) ───────────────────────────
ALLOWED_TOPICS = [
    "data protection", "personal data", "privacy law",
    "bảo vệ dữ liệu", "dữ liệu cá nhân", "pháp luật",
    "finance", "banking", "legal regulations",
    "tài chính", "ngân hàng", "quy định pháp luật",
    "technology", "general questions", "công nghệ", "câu hỏi chung",
]


class InputGuard:
    def __init__(self):
        self.analyzer   = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()

    def scrub_vn(self, text: str) -> str:
        for label, pattern in VN_PII.items():
            text = re.sub(pattern, f"[{label}]", text)
        return text

    def scrub_ner(self, text: str) -> str:
        if not text.strip():
            return text
        results = self.analyzer.analyze(text=text, language="en")
        return self.anonymizer.anonymize(text=text, analyzer_results=results).text

    def sanitize(self, text: str) -> tuple[str, float]:
        if not text:
            return text, 0.0
        text = text[:5000]            # cap very long inputs
        t0 = time.perf_counter()
        out = self.scrub_ner(self.scrub_vn(text))
        lat = (time.perf_counter() - t0) * 1000
        return out, lat

    async def sanitize_async(self, text: str):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.sanitize, text)


class TopicGuard:
    def __init__(self, topics=ALLOWED_TOPICS):
        from langchain_community.embeddings import HuggingFaceEmbeddings
        import numpy as np
        self._np = np
        self.emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.topics = topics
        self.topic_vecs = [self.emb.embed_query(t) for t in topics]

    def check(self, text: str) -> tuple[bool, str]:
        import numpy as np
        q = self.emb.embed_query(text)
        sims = [
            float(np.dot(q, tv) / (np.linalg.norm(q) * np.linalg.norm(tv) + 1e-9))
            for tv in self.topic_vecs
        ]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        best_topic = self.topics[best_idx]
        if best_sim > 0.15:
            return True, f"On topic: {best_topic} ({best_sim:.2f})"
        return False, (
            f"Sorry, I can only answer questions about: {', '.join(self.topics[:4])}... "
            f"Closest match was '{best_topic}' ({best_sim:.2f})."
        )

    async def check_async(self, text: str):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.check, text)


# ── Run C.1 test when called directly ───────────────────────────────────────
if __name__ == "__main__":
    guard = InputGuard()

    test_inputs = [
        "Hi, I'm John Smith from Microsoft. Email: john@ms.com",
        "Call me at +1-555-1234 or visit 123 Main Street, NYC",
        "Số CCCD của tôi là 012345678901",
        "Liên hệ qua 0987654321 hoặc tax 0123456789-001",
        "Customer Nguyễn Văn A, CCCD 098765432101, phone 0912345678",
        "",                          # empty
        "Just a normal question",    # no PII
        "A" * 5000,                  # very long
        "Lý Văn Bình ở 123 Lê Lợi",
        "tax_code:0123456789-001 cccd:012345678901",
    ]

    rows = []
    for t in test_inputs:
        out, lat = guard.sanitize(t)
        found = t != out and bool(out.strip()) or (len(t) > 0 and t != out)
        rows.append({
            "input":       t[:80],
            "output":      out[:80],
            "pii_found":   t != out,
            "latency_ms":  round(lat, 2),
        })

    df = pd.DataFrame(rows)
    out_path = os.path.join(ROOT, "phase-c", "pii_test_results.csv")
    df.to_csv(out_path, index=False)
    print(df.to_string())
    detection = df["pii_found"].sum()
    print(f"\nPII detection: {detection}/{len(df)} rows ({detection/len(df):.0%})")
    p95 = df["latency_ms"].quantile(0.95)
    print(f"Latency P95: {p95:.1f}ms  (target < 50ms)")
    print(f"Saved {out_path}")
