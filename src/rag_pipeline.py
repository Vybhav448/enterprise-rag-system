"""
RAGPipeline for RAG System – Orchestrates everything:

- Document ingestion and embedding
- Query handling: preprocessing, retrieval, LLM answer generation
- Source/citation attributions
- Detailed stats, batch processing, cache, and metrics

Example usage:
    from src.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline()
    pipeline.ingest_documents(paths=['docs/doc1.pdf', 'docs/doc2.txt'])
    result = pipeline.query('What is hybrid retrieval?')
    print(result['answer'])
"""

import logging
import time
from typing import List, Dict, Any, Optional, Union
from collections import defaultdict
from functools import lru_cache

import numpy as np

from src.document_processor import DocumentProcessor, Document
from src.embeddings import EmbeddingGenerator
from src.retriever import HybridRetriever
from src.llm_interface import LLMInterface
# from document_processor import DocumentProcessor, Document
# from embeddings import EmbeddingGenerator
# from retriever import HybridRetriever
# from llm_interface import LLMInterface


_logger = logging.getLogger(__name__)

class RAGPipeline:
    """
    Production-ready RAG pipeline integrating retrieval and LLM for answers.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        embedding_model: str = 'all-MiniLM-L6-v2',
        embedding_device: str = 'cpu',
        retriever_alpha: float = 0.5,
        retriever_min_score: float = 0.0,
        llm_model: str = 'sshleifer/tiny-gpt2',
        llm_device: str = 'cpu',
        llm_template: str = 'RAG_QA',
        max_contexts: int = 8,
        max_sources: int = 5
    ):
        """
        Initialize the RAG pipeline.
        """
        self.processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.embedder = EmbeddingGenerator(
            model_name=embedding_model,
            device=embedding_device
        )
        self.retriever = HybridRetriever(
            alpha=retriever_alpha,
            min_score=retriever_min_score
        )
        self.llm = LLMInterface(
            model_name=llm_model,
            device=llm_device,
            template=llm_template
        )
        self.context_max = max_contexts
        self.sources_max = max_sources

        self.ingested_docs: List[Document] = []   # Holds Document objects
        self.doc_embeddings: Optional[np.ndarray] = None

        # Caching frequent queries: maps question→result
        self._query_cache = {}
        self._stats = defaultdict(int)            # For metrics

    def ingest_documents(
        self,
        documents: Optional[List[Dict[str, Any]]] = None,
        paths: Optional[List[str]] = None
    ) -> None:
        """
        Ingest documents via paths or pre-loaded dicts (content + metadata).
        Processes and embeds all docs and sets up the retriever.
        """
        t0 = time.time()
        docs: List[Document] = []
        try:
            if paths:
                docs = self.processor.load_documents(paths, cache=True)
            if documents:
                for doc in documents:
                    # Supports {content, metadata, ...}
                    d = Document(
                        content=doc["content"],
                        metadata=doc.get("metadata"),
                        source=doc.get("source", "user_uploaded")
                    )
                    docs.append(d)
            if not docs:
                raise ValueError("No documents provided for ingestion.")

            chunked = self.processor.chunk_documents(docs, strategy="fixed")
            chunks_text = [c.text for c in chunked]
            embeddings = self.embedder.encode_batch(chunks_text, batch_size=32)
            # Save for retriever
            self.ingested_docs = chunked
            self.doc_embeddings = embeddings
            # Configure retriever
            self.retriever.add_documents(
                [c.to_dict() for c in chunked], embeddings
            )
            self._stats["docs_ingested"] += len(chunked)
            self._stats["last_ingest_duration"] = time.time() - t0
            _logger.info(f"Ingested and indexed {len(chunked)} chunks in {self._stats['last_ingest_duration']:.2f}s")
        except Exception as e:
            _logger.error(f"Document ingestion failed: {e}")
            raise

    @lru_cache(maxsize=128)
    def _preprocess_query(self, question: str) -> str:
        """
        Preprocess query: basic cleaning, expand abbreviations, lowercasing, etc.
        More advanced NLP can be plugged in here.
        """
        q = question.strip().lower()
        q = q.replace("eg.", "for example").replace("i.e.", "that is")
        return q

    def query(self, question: str) -> Dict[str, Any]:
        """
        Core RAG process: preprocess, retrieve, LLM generate, attribute sources.

        Returns:
            Dict with: answer, sources, confidence, processing_time, context_used
        """
        start = time.time()
        try:
            clean_q = self._preprocess_query(question)
            # Vectorize
            q_embedding = self.embedder.encode(clean_q)
            # Retrieve

            retrieved = self.retriever.retrieve(
                clean_q, q_embedding, top_k=self.context_max, return_explanations=True
            )
            # Context

            context_chunks = [r['text'] for r in retrieved][:self.context_max]
            ## Token limits - safe for small models (uncomment for large models)
            # model_max_ctx = getattr(self.llm.model.config, 'n_positions', 1024)
            # max_context_tokens = model_max_ctx - 70  # reserve 70 for answer
            #
            # context_chunks = []
            # tok_count = 0
            # for r in retrieved:
            #     tokens = len(self.llm.tokenizer.encode(r["text"]))
            #     if tok_count + tokens > max_context_tokens:
            #         break
            #     context_chunks.append(r["text"])
            #     tok_count += tokens
            context = "\n\n".join(context_chunks)

            # Compose prompt
            context = "\n\n".join(context_chunks)
            # Generate answer
            answer = self.llm.generate(context, question)
            # Score/Conf
            context_scores = [r['_retriever_score'] for r in retrieved]
            confidence = float(np.mean(context_scores)) if context_scores else 0.0

            out = {
                "answer": answer,
                "sources": [
                    {
                        "source": r.get("source") or r.get("metadata", {}).get("source"),
                        "retriever_score": r['_retriever_score'],
                        "context": r['text']
                    }
                    for r in retrieved[:self.sources_max]
                ],
                "confidence": confidence,
                "processing_time": time.time() - start,
                "context_used": context_chunks
            }
            self._query_cache[question] = out
            self._stats['queries'] += 1
            self._stats['last_query_time'] = out['processing_time']
            self._stats['avg_query_time'] = (
                self._stats['avg_query_time'] * (self._stats['queries'] - 1) + out['processing_time']
            ) / self._stats['queries']
            _logger.info(f"Query processed in {out['processing_time']:.2f}s")
            return out
        except Exception as e:
            _logger.error(f"RAG query error: {e}")
            return {
                "answer": "",
                "sources": [],
                "confidence": 0.0,
                "processing_time": time.time() - start,
                "context_used": []
            }

    def batch_query(self, questions: List[str]) -> List[Dict]:
        """
        Batch query API for efficient multi-question runs.
        """
        results = []
        for q in questions:
            try:
                res = self.query(q)
                results.append(res)
            except Exception as e:
                _logger.error(f"Batch query error: {e}")
                results.append({
                    "answer": "",
                    "sources": [],
                    "confidence": 0.0,
                    "processing_time": 0,
                    "context_used": []
                })
        return results

    def get_stats(self) -> Dict[str, Any]:
        """
        Get internal statistics: latency, accuracy, cache hit/miss, etc.
        """
        cache_hits = sum(1 for v in self._query_cache.values())
        return {
            **self._stats,
            "cache_size": len(self._query_cache),
            "cache_hits": cache_hits,
            "documents": len(self.ingested_docs),
            "embed_matrix_shape": self.doc_embeddings.shape if self.doc_embeddings is not None else (0, 0)
        }

    def clear_documents(self) -> None:
        """
        Clear all ingested documents/embeddings.
        """
        self.ingested_docs = []
        self.doc_embeddings = None
        self.retriever.docs.clear()
        self.retriever.embeddings = None
        self._query_cache.clear()
        _logger.info("Cleared all documents and cache.")

    def __repr__(self):
        return f"RAGPipeline(docs={len(self.ingested_docs)}, cache={len(self._query_cache)})"

# # === Example Usage ===
# if __name__ == "__main__":
#     import logging
#     logging.basicConfig(level=logging.INFO)
#     pipeline = RAGPipeline(
#         chunk_size=256,
#         embedding_model="all-MiniLM-L6-v2",
#         retriever_alpha=0.6,
#         llm_model="sshleifer/tiny-gpt2"
#     )
#     # Example ingestion
#     pipeline.ingest_documents(paths=["../data/doc1.pdf"])
#     # Simple query
#     res = pipeline.query("What is the topic in the text?")
#     print("Answer:", res["answer"])
#     # Batch query
#     questions = ["Topic?", "What is RAG?"]
#     batch = pipeline.batch_query(questions)
#     print("Batch Results:", batch)
#     print("Pipeline Stats:", pipeline.get_stats())
# #     # Initialize pipeline (keep defaults/small model for dev)
# #     pipeline = RAGPipeline(
# #         embedding_model='all-MiniLM-L6-v2',
# #         llm_model='sshleifer/tiny-gpt2',  # use small model
# #         llm_device='cpu'
# #     )
# #
# #     # Ingest your document (uses the document_processor, embeddings, retriever under the hood)
# #     pipeline.ingest_documents(paths=['../data/doc1.pdf'])
# #
# #     # Your test query
# #     query = "What do we need to do in activity 1 and how long it takes?"
# #
# #     # Run the query
# #     result = pipeline.query(query)
# #
# #     # Print the answer and supporting info
# #     print("Answer:", result['answer'])
# #     print("Sources:", result['sources'])
# #     print("Confidence:", result['confidence'])
# #     print("Processing time:", result['processing_time'])
# #     print("Context used:\n", "\n---\n".join(result['context_used']))
