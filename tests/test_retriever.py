# enterprise-rag-system/tests/test_retriever.py
import numpy as np
from src.config import RetrievalConfig
from src.document_processor import Chunk
from src.retriever import HybridRetriever

def test_hybrid_retriever_basic():
    chunks = [
        Chunk(id="1", text="Machine learning systems", metadata={}),
        Chunk(id="2", text="Cooking recipes and food", metadata={}),
        Chunk(id="3", text="Neural networks and embeddings", metadata={}),
    ]
    embeds = np.eye(3)  # toy
    cfg = RetrievalConfig(top_k=2, bm25_weight=0.5, vector_weight=0.5, normalize_scores=True)
    retr = HybridRetriever(cfg, chunks, embeds)
    q = "embeddings"
    q_vec = np.array([0, 0, 1], dtype=float)
    results = retr.retrieve(q, q_vec)
    assert len(results) == 2
    assert any("embeddings" in r.chunk.text for r in results)
