# enterprise-rag-system/src/embeddings.py
"""
Embeddings Module for Enterprise RAG System

- Uses sentence-transformers for embeddings
- Batch processing and progress bars for efficient large-scale encoding
- In-memory LRU Cache to avoid redundant computations
- Supports multiple models, GPU/CPU auto-detection
- Production-ready, type-safe, comprehensive error handling and logging

Example Usage:
    from src.embeddings import EmbeddingGenerator
    from src.config import get_config

    config = get_config()
    generator = EmbeddingGenerator(
        model_name=config.get("embeddings.model_name", "all-MiniLM-L6-v2"),
        device=config.get("embeddings.device", "cuda")
    )
    emb1 = generator.encode("A simple test")
    embs = generator.encode_batch(["Text one", "Text two"], batch_size=32)
"""

import logging
from typing import List, Union, Optional
import threading
from functools import lru_cache

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    raise ImportError("sentence-transformers is required. Install with: pip install sentence-transformers")

try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

_logger = logging.getLogger(__name__)

SUPPORTED_MODELS = {
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
}


def _auto_device(preference: str = "cuda") -> str:
    import torch
    if preference == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _hash_inputs(model_name: str, texts: Union[str, List[str]]) -> int:
    from hashlib import md5
    if isinstance(texts, str):
        data = texts
    else:
        data = " ".join(texts)
    key = f"{model_name}::{data}"
    return int(md5(key.encode('utf-8')).hexdigest(), 16)


class LRUCache:
    """
    A simple LRU cache for batch and single encodings.
    Thread-safe for multi-threaded batch processing.
    """

    def __init__(self, maxsize: int = 1024):
        from collections import OrderedDict
        self._cache = OrderedDict()
        self._lock = threading.Lock()
        self.maxsize = maxsize

    def get(self, key):
        with self._lock:
            if key not in self._cache:
                return None
            self._cache.move_to_end(key)
            return self._cache[key]

    def set(self, key, value):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            if len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)

    def clear(self):
        with self._lock:
            self._cache.clear()


class EmbeddingGenerator:
    """
    Embedding generator for RAG system powered by sentence-transformers.

    Features:
      - Batch encoding
      - LRU in-memory caching
      - GPU/CPU auto-detection
      - Logging and error handling
      - Model dimension, progress bars

    Args:
        model_name (str): Name of the transformer model.
        device (str): "cuda", "cpu", or None (auto).
        cache_size (int): LRU cache size for embeddings.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None, cache_size: int = 2048):
        """
        Initialize embedding generator.

        Args:
            model_name (str): Model to load ("all-MiniLM-L6-v2", "all-mpnet-base-v2", or custom)
            device (str): "cuda", "cpu", or None (auto-detect)
            cache_size (int): LRU cache size for encoded texts
        """
        self.model_name = model_name or "all-MiniLM-L6-v2"
        self.device = _auto_device(device)
        self.supported_models = SUPPORTED_MODELS
        self._cache = LRUCache(maxsize=cache_size)

        try:
            _logger.info(f"Loading embedding model: {self.model_name} on device: {self.device}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as e:
            _logger.error(f"Failed to load model '{self.model_name}': {str(e)}")
            raise

        _logger.info(f"EmbeddingGenerator initialized with model: {self.model_name}")

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encode a single text or a list of texts into embedding(s).

        Args:
            texts (str or List[str]): Text or list of texts.

        Returns:
            np.ndarray: Embeddings (shape: [n_texts, emb_dim] or [emb_dim])
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("No texts provided for encoding.")
        key = _hash_inputs(self.model_name, texts)
        cached = self._cache.get(key)
        if cached is not None:
            _logger.debug("Embedding returned from cache.")
            return cached

        try:
            emb = self.model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True,
                                    device=self.device)
            if len(emb) == 1:
                emb = emb[0]
            self._cache.set(key, emb)
            return emb
        except Exception as e:
            _logger.error(f"Embedding failed: {e}")
            raise

    def encode_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """
        Encode a batch of texts with optional progress bar.

        Args:
            texts (List[str]): List of texts to encode.
            batch_size (int): Batch size.
            show_progress (bool): Show progress bar if tqdm is available.

        Returns:
            np.ndarray: [N, emb_dim]
        """
        if not texts:
            raise ValueError("Empty input: Provide at least one text for embedding.")

        outputs = []
        n = len(texts)
        emb_dim = self.get_embedding_dimension()
        pbar = None
        if show_progress and HAS_TQDM and n > batch_size:
            pbar = tqdm(total=n, desc="Batch Encoding")

        for start in range(0, n, batch_size):
            batch = texts[start:start + batch_size]
            emb = self.encode(batch)
            outputs.append(emb)
            if pbar:
                pbar.update(len(batch))
        if pbar:
            pbar.close()
        try:
            arr = np.vstack(outputs).reshape(n, emb_dim)
            return arr
        except Exception as e:
            _logger.error(f"Failed to combine embeddings: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """
        Return the embedding dimension of the current model.

        Returns:
            int: Embedding dimension.
        """
        if hasattr(self.model, "get_sentence_embedding_dimension"):
            return self.model.get_sentence_embedding_dimension()
        return self.supported_models.get(self.model_name, 384)

    def clear_cache(self) -> None:
        """
        Clear the embedding LRU cache.
        """
        self._cache.clear()
        _logger.info("Embedding cache cleared.")

    @staticmethod
    def available_models() -> List[str]:
        """
        Return a list of available supported model names.

        Returns:
            List[str]: Supported model names.
        """
        return list(SUPPORTED_MODELS.keys())

    def __repr__(self) -> str:
        return f"EmbeddingGenerator(model_name={self.model_name}, device={self.device}, emb_dim={self.get_embedding_dimension()})"


# # === Example Usage ===
# if __name__ == "__main__":
#     import numpy as np
#
#     logging.basicConfig(level=logging.INFO)
#     generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2", device="cpu")
#
#     # Encode single text
#     emb = generator.encode("How does the RAG system work?")
#     print("Embedding:", emb.shape if isinstance(emb, np.ndarray) else type(emb))
#
#     # Encode batch
#     texts = ["First sentence.", "Second sentence.", "Third..."]
#     embs = generator.encode_batch(texts, batch_size=2, show_progress=True)
#     print("Batch emb shape:", embs.shape)
#
#     # Cache management
#     generator.clear_cache()
#     print("Cache cleared.")
#
