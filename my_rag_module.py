"""
Wrapper for Day 18 RAG pipeline.
Monkey-patches DenseSearch to use HuggingFace embeddings (384-dim)
instead of Ollama, so the pipeline runs without a local Ollama server.
"""
import os, sys

day18_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Day18-Track3-VuDuyLinh_2A202600460-DuongTrungHieu_2A202600051",
)
sys.path.insert(0, day18_dir)

# ── Step 1: patch config BEFORE any Day18 module is imported ────────────────
import config as day18_config
day18_config.EMBEDDING_DIM = 384          # all-MiniLM-L6-v2 outputs 384-dim

# ── Step 2: load the HF model once ─────────────────────────────────────────
from sentence_transformers import SentenceTransformer
_hf_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ── Step 3: monkey-patch DenseSearch._get_embedding ────────────────────────
from src import m2_search                 # imports config.EMBEDDING_DIM=384 now

def _hf_get_embedding(self, text: str) -> list:
    return _hf_model.encode(text, normalize_embeddings=True).tolist()

m2_search.DenseSearch._get_embedding = _hf_get_embedding

# ── Step 4: build pipeline ──────────────────────────────────────────────────
from src.pipeline import build_pipeline, run_query

print("Initializing RAG Pipeline (HuggingFace 384-dim embeddings)...")
search, reranker = build_pipeline()
print("RAG Pipeline ready!")


def my_rag_pipeline(query: str) -> tuple[str, list[str]]:
    """Run the Day18 RAG pipeline. Returns (answer, contexts)."""
    return run_query(query, search, reranker)
