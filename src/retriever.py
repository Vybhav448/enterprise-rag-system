"""
HybridRetriever module for enterprise RAG system

- Hybrid keyword (BM25) + vector (cosine similarity) retrieval
- Configurable alpha weighting, ranking strategies, and top_k
- In-memory numpy vector database for fast similarity search
- Detailed error handling, logging, type hints, and explanations

Example usage:
    from src.retriever import HybridRetriever
    retriever = HybridRetriever(alpha=0.5)
    retriever.add_documents(docs, embeddings)
    results = retriever.retrieve("What is hybrid retrieval?", query_embedding, top_k=5)
"""

import logging
import re
from typing import List, Tuple, Dict, Optional, Union
import numpy as np

_logger = logging.getLogger(__name__)

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    raise ImportError("rank-bm25 is required. Install via: pip install rank-bm25")

class HybridRetriever:
    """
    HybridRetriever for RAG: combines BM25 keyword and vector similarity search.

    - BM25 index (rank-bm25)
    - In-memory numpy embedding matrix
    - Configurable hybrid scoring and tie-breaking

    Args:
        alpha (float): BM25/vector weighting [0,1]. alpha=1 -> pure BM25.
        bm25_k1 (float): BM25 k1 parameter
        bm25_b (float): BM25 b parameter
        min_score (float): Minimum combined score to return a result
        tie_breaker (str): 'bm25', 'vector', or 'max' for tie situations
    """

    def __init__(
        self,
        alpha: float = 0.5,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        min_score: float = 0.0,
        tie_breaker: str = "bm25"
    ):
        """
        Initialize hybrid retriever.

        Args:
            alpha (float): Weight for BM25 [0,1]
            bm25_k1 (float): BM25 parameter
            bm25_b (float): BM25 parameter
            min_score (float): Minimum allowed result score
            tie_breaker (str): 'bm25', 'vector', or 'max'
        """
        self.alpha = np.clip(alpha, 0, 1)
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.min_score = min_score
        self.tie_breaker = tie_breaker
        self.docs: List[Dict] = []
        self.texts: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        self.embeddings: Optional[np.ndarray] = None
        self._id_map: List[int] = []

        _logger.info(f"HybridRetriever initialized (alpha={self.alpha}, min_score={self.min_score})")

    def add_documents(self, documents: List[Dict], embeddings: np.ndarray) -> None:
        """
        Add documents (text+metadata) and their precomputed embeddings.

        Args:
            documents (List[Dict]): Each dict with at least 'content' or 'text'
            embeddings (np.ndarray): Shape [N, dim]
        """
        if not documents or embeddings is None or len(documents) != len(embeddings):
            raise ValueError("Mismatched documents/embeddings.")

        # Auto-handle both "content" and "text" keys from upstream pipeline
        self.texts = [self._tokenize(doc.get('content', doc.get('text', ''))) for doc in documents]
        self.docs = documents
        self.bm25 = BM25Okapi(self.texts)
        self.embeddings = embeddings.astype(np.float32)
        self._id_map = list(range(len(documents)))
        _logger.info(f"Added {len(documents)} docs to BM25/vector index.")

    def retrieve(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
        return_explanations: bool = False
    ) -> List[Dict]:
        """
        Retrieve top_k docs for a query using hybrid score.

        Args:
            query (str): User query
            query_embedding (np.ndarray): Embedding vector for query
            top_k (int): Results to return
            return_explanations (bool): Include scoring breakdown

        Returns:
            List[Dict]: List of ranked result dicts
        """
        bm25_r = self.bm25_search(query, top_k * 3)
        vec_r = self.vector_search(query_embedding, top_k * 3)

        hybrid_r = self.hybrid_search(bm25_r, vec_r, self.alpha)
        # Sort by score descending, apply min_score filter and tie-breaking
        hybrid_r = [(i, s) for (i, s) in sorted(
            hybrid_r, key=lambda x: -x[1]
        ) if s >= self.min_score]

        final = []
        explained = {}
        bm25_maps = dict(bm25_r)
        vec_maps = dict(vec_r)

        for idx, score in hybrid_r[:top_k]:
            doc = self.docs[idx].copy()
            doc['_retriever_score'] = float(score)
            if return_explanations:
                doc['_bm25_norm'] = float(bm25_maps.get(idx, 0.0))
                doc['_vector_norm'] = float(vec_maps.get(idx, 0.0))
                doc['_retriever_alpha'] = float(self.alpha)
            final.append(doc)
        return final

    def bm25_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        BM25 keyword search.

        Args:
            query (str): Query string
            top_k (int): Number to return

        Returns:
            List[Tuple[int, float]]: (doc_index, bm25_score)
        """
        if not self.bm25:
            raise ValueError("BM25 index not initialized.")
        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        sorted_idxs = np.argsort(scores)[::-1][:top_k]
        return [(i, float(scores[i])) for i in sorted_idxs if scores[i] > 0]

    def vector_search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Cosine similarity vector search.

        Args:
            query_embedding (np.ndarray): shape [dim] or [1, dim]
            top_k (int): Number to return

        Returns:
            List[Tuple[int, float]]: (doc_index, cosine_similarity)
        """
        if self.embeddings is None or len(self.embeddings) == 0:
            raise ValueError("Embeddings not available.")
        if len(query_embedding.shape) == 2:
            query_embedding = query_embedding.squeeze()
        emb_norm = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        q_norm = query_embedding / np.linalg.norm(query_embedding)
        sims = np.dot(emb_norm, q_norm)
        sorted_idxs = np.argsort(sims)[::-1][:top_k]
        return [(i, float(sims[i])) for i in sorted_idxs if sims[i] > 0]

    def hybrid_search(
        self,
        bm25_results: List[Tuple[int, float]],
        vector_results: List[Tuple[int, float]],
        alpha: float
    ) -> List[Tuple[int, float]]:
        """
        Combine BM25 and vector scores using weighted sum.
        Normalize all scores into [0, 1] before combining.

        Args:
            bm25_results (List[Tuple[int, float]]): (doc_index, bm25_score)
            vector_results (List[Tuple[int, float]]): (doc_index, similarity)
            alpha (float): Weight for BM25 (0 to 1)

        Returns:
            List[Tuple[int, float]]: document index, hybrid score
        """
        bm25_map = dict(bm25_results)
        vec_map = dict(vector_results)
        all_ids = set(bm25_map.keys()).union(vec_map.keys())
        bm25_scores = np.array(list(bm25_map.values()) or [0])
        vec_scores = np.array(list(vec_map.values()) or [0])
        # Normalization
        b_min, b_max = float(bm25_scores.min()), float(bm25_scores.max())
        v_min, v_max = float(vec_scores.min()), float(vec_scores.max())

        def norm(s, s_min, s_max):
            if s_max == s_min:
                return 0.0
            return (s - s_min) / (s_max - s_min)

        result = []
        for idx in all_ids:
            b_score = norm(bm25_map.get(idx, 0.), b_min, b_max) if idx in bm25_map else 0.0
            v_score = norm(vec_map.get(idx, 0.), v_min, v_max) if idx in vec_map else 0.0
            final_score = alpha * b_score + (1 - alpha) * v_score
            result.append((idx, final_score))
        return result

    @staticmethod
    # def _tokenize(text: str) -> List[str]:
    #     """
    #     Simple tokenizer: whitespace/lowercase. Replace with more sophisticated for prod.
    #     """
    #     return text.lower().split()

    def _tokenize(text: str) -> List[str]:
        # Remove punctuation, lower, then split
        text = re.sub(r'[^\w\s]', '', text)
        return text.lower().split()

    def __repr__(self):
        return (
            f"HybridRetriever(alpha={self.alpha}, bm25_docs={len(self.docs) if self.docs else 0}, "
            f"vector_dim={self.embeddings.shape[1] if self.embeddings is not None else 0})"
        )

# # === Example Usage ===
# if __name__ == "__main__":
#     import numpy as np
#     logging.basicConfig(level=logging.INFO)
#     documents = [
#         {"content": "The cat sat on the mat.", "meta": 1},
#         {"content": "Dogs and cats are common pets.", "meta": 2},
#         {"content": "Cosine similarity is widely used in NLP.", "meta": 3}
#     ]
#     # Fake embeddings (384 dim)
#     rng = np.random.default_rng(42)
#     embeddings = rng.normal(size=(3, 384)).astype(np.float32)
#     retriever = HybridRetriever(alpha=0.5)
#     retriever.add_documents(documents, embeddings)
#
#     # Example query
#     query = "cat pet"
#     # Example query embedding (as random demo)
#     q_emb = rng.normal(size=(384,)).astype(np.float32)
#     results = retriever.retrieve(query, q_emb, top_k=2, return_explanations=True)
#     for r in results:
#         print(f"Doc: {r['content']}, Score: {r['_retriever_score']:.3f}, BM25: {r.get('_bm25_norm')}, Cosine: {r.get('_vector_norm')}")
