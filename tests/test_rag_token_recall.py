import numpy as np
import pytest
from src.document_processor import DocumentProcessor, Metadata, Document
from src.embeddings import EmbeddingGenerator
from src.retriever import HybridRetriever

def test_bm25_token_recall():
    docs = [
        {"text": "The agent must complete the main assignment today."},
        {"content": "Activity checklist: read docs, then fix assignment issues."},
        {"content": "Irrelevant text about oranges."}
    ]
    # The content includes "assignment" as a stand-alone word and in context.
    vectors = np.random.rand(3, 8).astype(np.float32)

    r = HybridRetriever(alpha=1.0)
    r.add_documents(docs, vectors)
    # Test lower and upper case, plural etc
    hits = r.bm25_search("Assignment", top_k=3)
    print("BM25 Token Recall for 'assignment':", hits)
    scores = r.bm25.get_scores(["assignment"])
    # print("BM25 corpus:", [c['content'] for c in docs])
    print("Tokens:", r.texts)
    print("Raw BM25 scores:", scores)
    print("Returned:", hits)
    assert hits, "BM25 should recall at least one doc with 'assignment'"

    hits = r.bm25_search("Agent", top_k=3)
    print("BM25 Token Recall for 'Agent':", hits)
    scores = r.bm25.get_scores(["Agent"])
    # print("BM25 corpus:", [c['content'] for c in docs])
    print("Tokens:", r.texts)
    print("Raw BM25 scores:", scores)
    print("Returned:", hits)
    assert hits, "BM25 should recall docs with word 'Agent'"

    hits = r.bm25_search("assignments", top_k=3)  # Plural (should be no match)
    scores = r.bm25.get_scores(["assignments"])
    # print("BM25 corpus:", [c['content'] for c in docs])
    print("Tokens:", r.texts)
    print("Raw BM25 scores:", scores)
    print("Returned:", hits)
    print("BM25 Token Recall for 'assignments' (plural):", hits)
    # Assert not hits if you don't use stemming

def test_vector_token_recall():
    docs = [
        {"content": "Artificial Intelligence agent assignment."},
        {"content": "This is something else entirely."}
    ]
    # Craft query vector to be identical to first doc
    vectors = np.zeros((2, 8), dtype=np.float32)
    vectors[0] = 1.0  # Query exactly matches
    vectors[1] = 0.0
    r = HybridRetriever(alpha=0.0)
    r.add_documents(docs, vectors)
    query_vec = np.ones(8, dtype=np.float32)
    hits = r.vector_search(query_vec, top_k=2)
    print("Vector Recall hits:", hits)
    assert hits, "Vector search should recall at least one doc"

def test_hybrid_token_recall():
    docs = [
        {"content": "The first chunk is about an assignment."},
        {"content": "Another unrelated chunk."}
    ]
    vectors = np.array([[0.5] * 8, [0.1] * 8], dtype=np.float32)
    r = HybridRetriever(alpha=0.5)
    r.add_documents(docs, vectors)
    query_vec = np.ones(8, dtype=np.float32)
    bm25 = r.bm25_search("assignment", top_k=2)
    print("Hybrid BM25 hits:", bm25)
    hybrid = r.hybrid_search(bm25, r.vector_search(query_vec, top_k=2), 0.5)
    print("Hybrid merged hits:", hybrid)
    assert hybrid, "Hybrid should recall at least one doc"

