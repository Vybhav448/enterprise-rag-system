# enterprise-rag-system/tests/test_document_processor.py
import os
from src.config import ChunkingConfig
from src.document_processor import DocumentProcessor

def test_semantic_chunking_txt(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("Sentence one. Sentence two! Sentence three?")
    dp = DocumentProcessor(ChunkingConfig(strategy="semantic", max_chars=30, min_chars=5))
    chunks = dp.ingest_paths([str(p)])
    assert len(chunks) >= 2
    assert all(c.metadata["source"].endswith("a.txt") for c in chunks)
