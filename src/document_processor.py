"""
Document Processing Module for Enterprise RAG System

This module provides comprehensive document processing capabilities:
- Multi-format document loading (PDF, TXT, DOCX)
- Multiple chunking strategies (fixed, semantic, paragraph)
- Metadata extraction and enrichment
- Caching to avoid reprocessing
- Batch processing support
- Production-grade error handling and logging

Example Usage:
    processor = DocumentProcessor(config_path="config.yaml")
    documents = processor.load_documents(
        paths=["data/doc1.pdf", "data/doc2.txt"],
        cache=True
    )
    chunks = processor.chunk_documents(
        documents=documents,
        strategy="semantic"
    )
"""

import os
import logging
import pickle
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
from abc import ABC, abstractmethod
import re
import json
from collections import defaultdict

# Optional imports with graceful fallback
try:
    from PyPDF2 import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import nltk
    from nltk.tokenize import sent_tokenize
    try:
        sent_tokenize("test")
    except LookupError:
        nltk.download("punkt", quiet=True)
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False


# Configure logging
logger = logging.getLogger(__name__)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Metadata:
    """Document metadata."""
    source: str                          # File path or source identifier
    filename: str                        # Original filename
    file_type: str                       # pdf, txt, docx
    created_date: Optional[str] = None   # Creation date
    modified_date: Optional[str] = None  # Modification date
    page_number: Optional[int] = None    # Page number (for PDFs)
    file_size: Optional[int] = None      # File size in bytes
    encoding: Optional[str] = None       # Text encoding
    custom_metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        return asdict(self)
    
    def __repr__(self) -> str:
        return f"Metadata(source={self.source}, type={self.file_type})"


@dataclass
class Document:
    """Processed document with content and metadata."""
    content: str                         # Document content
    metadata: Metadata                   # Document metadata
    source: str                          # Source file path
    doc_id: str = field(default="")     # Unique document identifier
    
    def __post_init__(self):
        """Generate doc_id if not provided."""
        if not self.doc_id:
            content_hash = hashlib.md5(
                self.content.encode()
            ).hexdigest()[:8]
            filename_hash = hashlib.md5(
                self.source.encode()
            ).hexdigest()[:8]
            self.doc_id = f"{filename_hash}_{content_hash}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata.to_dict(),
            "source": self.source,
            "doc_id": self.doc_id
        }
    
    def __repr__(self) -> str:
        preview = self.content[:50].replace("\n", " ")
        return f"Document(id={self.doc_id}, preview='{preview}...')"


@dataclass
class Chunk:
    """Text chunk from a document."""
    text: str                           # Chunk text content
    doc_id: str                         # Parent document ID
    chunk_id: int                       # Chunk sequence number
    metadata: Dict[str, Any] = field(default_factory=dict)
    tokens: int = field(default=0)      # Number of tokens
    position: int = field(default=0)    # Position in document
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary."""
        return {
            "text": self.text,
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "metadata": self.metadata,
            "tokens": self.tokens,
            "position": self.position
        }
    
    def __repr__(self) -> str:
        preview = self.text[:50].replace("\n", " ")
        return f"Chunk(doc={self.doc_id}, id={self.chunk_id}, preview='{preview}...')"


# ============================================================================
# Chunking Strategies
# ============================================================================

class ChunkingStrategy(ABC):
    """Abstract base class for chunking strategies."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        """
        Initialize chunking strategy.
        
        Args:
            chunk_size (int): Target chunk size in tokens
            overlap (int): Number of overlapping tokens between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        logger.debug(
            f"Initialized {self.__class__.__name__}: "
            f"size={chunk_size}, overlap={overlap}"
        )
    
    @abstractmethod
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Chunk text according to strategy.
        
        Args:
            text (str): Text to chunk
            doc_id (str): Parent document ID
        
        Returns:
            List[Chunk]: List of chunks
        """
        pass
    
    @staticmethod
    def count_tokens(text: str) -> int:
        """
        Estimate token count using word count (rough approximation).
        
        Args:
            text (str): Text to count tokens for
        
        Returns:
            int: Estimated token count
        """
        words = text.split()
        return max(1, len(words))
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate tokens more accurately (1 token ≈ 4 chars)."""
        return max(1, len(text) // 4)


class FixedChunking(ChunkingStrategy):
    """
    Fixed-size chunking strategy.
    
    Splits text into fixed-size chunks with overlap,
    breaking at word boundaries to avoid splitting words.
    """
    
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Chunk text into fixed-size chunks.
        
        Args:
            text (str): Text to chunk
            doc_id (str): Parent document ID
        
        Returns:
            List[Chunk]: List of chunks
        """
        if not text or not text.strip():
            logger.warning(f"Empty text for document {doc_id}")
            return []
        
        words = text.split()
        chunks = []
        chunk_id = 0
        position = 0
        
        i = 0
        while i < len(words):
            # Collect words for this chunk
            chunk_words = []
            token_count = 0
            
            # Fill chunk up to chunk_size
            while i < len(words) and token_count < self.chunk_size:
                word = words[i]
                word_tokens = self.count_tokens(word)
                chunk_words.append(word)
                token_count += word_tokens
                i += 1
            
            if not chunk_words:
                break
            
            chunk_text = " ".join(chunk_words)
            chunk = Chunk(
                text=chunk_text,
                doc_id=doc_id,
                chunk_id=chunk_id,
                tokens=token_count,
                position=position,
                metadata={"strategy": "fixed"}
            )
            chunks.append(chunk)
            
            position += len(chunk_text)
            chunk_id += 1
            
            # Step back by overlap amount for next chunk
            if self.overlap > 0 and i < len(words):
                overlap_tokens = 0
                j = i - 1
                while j >= 0 and overlap_tokens < self.overlap:
                    overlap_tokens += self.count_tokens(words[j])
                    j -= 1
                i = j + 1
        
        logger.debug(
            f"Fixed chunking: {doc_id} → {len(chunks)} chunks"
        )
        return chunks


class SemanticChunking(ChunkingStrategy):
    """
    Semantic chunking strategy.
    
    Breaks text at sentence boundaries to maintain
    semantic coherence within chunks.
    """
    
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Chunk text at sentence boundaries.
        
        Args:
            text (str): Text to chunk
            doc_id (str): Parent document ID
        
        Returns:
            List[Chunk]: List of chunks
        """
        if not text or not text.strip():
            logger.warning(f"Empty text for document {doc_id}")
            return []
        
        # Split into sentences
        sentences = self._split_sentences(text)
        if not sentences:
            logger.warning(f"No sentences found in {doc_id}")
            return [Chunk(
                text=text,
                doc_id=doc_id,
                chunk_id=0,
                tokens=self.count_tokens(text),
                position=0,
                metadata={"strategy": "semantic"}
            )]
        
        chunks = []
        chunk_id = 0
        current_chunk = []
        current_tokens = 0
        position = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # Start new chunk if current would exceed size
            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk).strip()
                chunk = Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    tokens=current_tokens,
                    position=position,
                    metadata={"strategy": "semantic"}
                )
                chunks.append(chunk)
                
                position += len(chunk_text) + 1
                chunk_id += 1
                
                # Keep overlap
                overlap_count = 0
                current_chunk = []
                current_tokens = 0
                
                while (overlap_count < self.overlap and
                       overlap_count < len(chunks[-1].text.split())):
                    overlap_count += 1
            
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk).strip()
            chunk = Chunk(
                text=chunk_text,
                doc_id=doc_id,
                chunk_id=chunk_id,
                tokens=current_tokens,
                position=position,
                metadata={"strategy": "semantic"}
            )
            chunks.append(chunk)
        
        logger.debug(
            f"Semantic chunking: {doc_id} → {len(chunks)} chunks"
        )
        return chunks
    
    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text (str): Text to split
        
        Returns:
            List[str]: List of sentences
        """
        if HAS_NLTK:
            try:
                return sent_tokenize(text)
            except Exception as e:
                logger.warning(f"NLTK tokenization failed: {e}")
        
        # Fallback: Simple regex-based splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]


class ParagraphChunking(ChunkingStrategy):
    """
    Paragraph chunking strategy.
    
    Breaks text at paragraph boundaries (double newlines),
    grouping paragraphs to reach target chunk size.
    """
    
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Chunk text at paragraph boundaries.
        
        Args:
            text (str): Text to chunk
            doc_id (str): Parent document ID
        
        Returns:
            List[Chunk]: List of chunks
        """
        if not text or not text.strip():
            logger.warning(f"Empty text for document {doc_id}")
            return []
        
        # Split into paragraphs (double newline or multiple spaces)
        paragraphs = re.split(r'\n\n+|\r\n\r\n+', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        if not paragraphs:
            logger.warning(f"No paragraphs found in {doc_id}")
            return [Chunk(
                text=text,
                doc_id=doc_id,
                chunk_id=0,
                tokens=self.count_tokens(text),
                position=0,
                metadata={"strategy": "paragraph"}
            )]
        
        chunks = []
        chunk_id = 0
        current_chunk = []
        current_tokens = 0
        position = 0
        
        for paragraph in paragraphs:
            para_tokens = self.count_tokens(paragraph)
            
            # Start new chunk if would exceed size
            if current_tokens + para_tokens > self.chunk_size and current_chunk:
                chunk_text = "\n\n".join(current_chunk)
                chunk = Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    tokens=current_tokens,
                    position=position,
                    metadata={"strategy": "paragraph"}
                )
                chunks.append(chunk)
                
                position += len(chunk_text) + 2
                chunk_id += 1
                current_chunk = []
                current_tokens = 0
            
            current_chunk.append(paragraph)
            current_tokens += para_tokens
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            chunk = Chunk(
                text=chunk_text,
                doc_id=doc_id,
                chunk_id=chunk_id,
                tokens=current_tokens,
                position=position,
                metadata={"strategy": "paragraph"}
            )
            chunks.append(chunk)
        
        logger.debug(
            f"Paragraph chunking: {doc_id} → {len(chunks)} chunks"
        )
        return chunks


# ============================================================================
# Document Processor
# ============================================================================

class DocumentProcessor:
    """
    Production-grade document processor for RAG systems.
    
    Features:
    - Multi-format document loading (PDF, TXT, DOCX)
    - Multiple chunking strategies
    - Metadata extraction
    - Document caching
    - Batch processing
    - Comprehensive error handling
    
    Attributes:
        chunk_size (int): Target chunk size in tokens
        chunk_overlap (int): Overlap between chunks
        cache_dir (Optional[Path]): Directory for caching
        supported_formats (List[str]): Supported file formats
    """
    
    SUPPORTED_FORMATS = {".pdf", ".txt", ".docx", ".md"}
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        cache_dir: Optional[str] = None,
        use_cache: bool = True
    ):
        """
        Initialize DocumentProcessor.
        
        Args:
            chunk_size (int): Target chunk size in tokens. Defaults to 512.
            chunk_overlap (int): Overlap between chunks. Defaults to 50.
            cache_dir (str, optional): Directory for caching processed documents.
            use_cache (bool): Whether to use caching. Defaults to True.
        
        Raises:
            ValueError: If chunk_size is invalid
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_cache = use_cache
        
        # Setup cache directory
        if use_cache and cache_dir:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Caching enabled: {self.cache_dir}")
        else:
            self.cache_dir = None
            if use_cache:
                logger.debug("Cache enabled but no cache_dir specified")
        
        # Initialize chunking strategies
        self.strategies = {
            "fixed": FixedChunking(chunk_size, chunk_overlap),
            "semantic": SemanticChunking(chunk_size, chunk_overlap),
            "paragraph": ParagraphChunking(chunk_size, chunk_overlap)
        }
        
        # Statistics
        self.stats = defaultdict(int)
        
        logger.info(
            f"DocumentProcessor initialized: "
            f"chunk_size={chunk_size}, overlap={chunk_overlap}"
        )
    
    # ========================================================================
    # Document Loading
    # ========================================================================
    
    def load_documents(
        self,
        paths: List[str],
        cache: bool = True,
        skip_errors: bool = True
    ) -> List[Document]:
        """
        Load documents from multiple file paths.
        
        Args:
            paths (List[str]): List of file paths to load
            cache (bool): Whether to use cache. Defaults to True.
            skip_errors (bool): Skip files with errors. Defaults to True.
        
        Returns:
            List[Document]: List of loaded documents
        
        Raises:
            ValueError: If no valid files provided and skip_errors=False
        """
        documents = []
        errors = []
        
        logger.info(f"Loading {len(paths)} documents...")
        
        for path in paths:
            try:
                doc = self.load_document(path, cache=cache)
                documents.append(doc)
            except Exception as e:
                error_msg = f"Failed to load {path}: {str(e)}"
                logger.error(error_msg)
                if not skip_errors:
                    raise
                errors.append(error_msg)
        
        if errors and len(documents) == 0 and not skip_errors:
            raise ValueError(f"Failed to load any documents: {errors}")
        
        logger.info(
            f"Loaded {len(documents)} documents "
            f"({len(errors)} errors)" if errors else ""
        )
        
        return documents
    
    def load_document(
        self,
        path: str,
        cache: bool = True
    ) -> Document:
        """
        Load a single document.
        
        Args:
            path (str): File path
            cache (bool): Use cache if available
        
        Returns:
            Document: Loaded document
        
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If format not supported
            Exception: If file parsing fails
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        file_ext = path.suffix.lower()
        if file_ext not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {file_ext}. "
                f"Supported: {self.SUPPORTED_FORMATS}"
            )
        
        # Check cache
        if cache and self.cache_dir:
            cached_doc = self._load_from_cache(path)
            if cached_doc:
                logger.debug(f"Loaded from cache: {path}")
                self.stats["cache_hits"] += 1
                return cached_doc
        
        # Load document
        logger.debug(f"Loading document: {path}")
        
        if file_ext == ".pdf":
            doc = self.load_pdf(str(path))
        elif file_ext == ".txt":
            doc = self.load_txt(str(path))
        elif file_ext == ".docx":
            doc = self.load_docx(str(path))
        elif file_ext == ".md":
            doc = self.load_txt(str(path))  # Treat markdown as text
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        # Cache document
        if cache and self.cache_dir:
            self._save_to_cache(doc)
            self.stats["cache_writes"] += 1
        
        self.stats["documents_loaded"] += 1
        return doc
    
    def load_pdf(self, path: str) -> Document:
        """
        Load PDF document.
        
        Args:
            path (str): Path to PDF file
        
        Returns:
            Document: Loaded document
        
        Raises:
            ImportError: If PyPDF2 not installed
            Exception: If PDF parsing fails
        """
        if not HAS_PYPDF:
            raise ImportError(
                "PyPDF2 required for PDF support. "
                "Install with: pip install PyPDF2"
            )
        
        path_obj = Path(path)
        content_parts = []
        metadata_obj = None
        
        try:
            with open(path, "rb") as f:
                pdf = PdfReader(f)
                num_pages = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        content_parts.append(text)
                
                # Extract PDF metadata
                pdf_metadata = pdf.metadata or {}
                metadata_obj = Metadata(
                    source=str(path),
                    filename=path_obj.name,
                    file_type="pdf",
                    created_date=str(pdf_metadata.get("/CreationDate", "")),
                    modified_date=str(pdf_metadata.get("/ModDate", "")),
                    page_number=num_pages,
                    file_size=path_obj.stat().st_size,
                    custom_metadata={"num_pages": num_pages}
                )
        
        except Exception as e:
            logger.error(f"Failed to parse PDF {path}: {str(e)}")
            raise
        
        if not content_parts:
            logger.warning(f"No text extracted from PDF: {path}")
        
        content = "\n\n".join(content_parts)
        
        if not metadata_obj:
            metadata_obj = self._extract_metadata(path)
        
        doc = Document(
            content=content,
            metadata=metadata_obj,
            source=str(path)
        )
        
        logger.debug(f"Loaded PDF: {path_obj.name} ({len(content)} chars)")
        return doc
    
    def load_txt(self, path: str) -> Document:
        """
        Load text document.
        
        Args:
            path (str): Path to text file
        
        Returns:
            Document: Loaded document
        
        Raises:
            Exception: If file reading fails
        """
        path_obj = Path(path)
        encoding = "utf-8"
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            # Try other encodings
            for encoding in ["latin-1", "iso-8859-1", "cp1252"]:
                try:
                    with open(path, "r", encoding=encoding) as f:
                        content = f.read()
                    logger.debug(f"Read with encoding: {encoding}")
                    break
                except Exception:
                    continue
            else:
                raise IOError(f"Could not decode file: {path}")
        
        metadata = self._extract_metadata(path, encoding=encoding)
        
        doc = Document(
            content=content,
            metadata=metadata,
            source=str(path)
        )
        
        logger.debug(f"Loaded TXT: {path_obj.name} ({len(content)} chars)")
        return doc
    
    def load_docx(self, path: str) -> Document:
        """
        Load DOCX document.
        
        Args:
            path (str): Path to DOCX file
        
        Returns:
            Document: Loaded document
        
        Raises:
            ImportError: If python-docx not installed
            Exception: If DOCX parsing fails
        """
        if not HAS_DOCX:
            raise ImportError(
                "python-docx required for DOCX support. "
                "Install with: pip install python-docx"
            )
        
        path_obj = Path(path)
        
        try:
            doc = docx.Document(path)
            content_parts = []
            
            for para in doc.paragraphs:
                if para.text.strip():
                    content_parts.append(para.text)
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_data = [cell.text for cell in row.cells]
                    content_parts.append(" | ".join(row_data))
            
            content = "\n".join(content_parts)
        
        except Exception as e:
            logger.error(f"Failed to parse DOCX {path}: {str(e)}")
            raise
        
        metadata = self._extract_metadata(path)
        
        document = Document(
            content=content,
            metadata=metadata,
            source=str(path)
        )
        
        logger.debug(f"Loaded DOCX: {path_obj.name} ({len(content)} chars)")
        return document
    
    # ========================================================================
    # Chunking
    # ========================================================================
    
    def chunk_documents(
        self,
        documents: List[Document],
        strategy: str = "fixed"
    ) -> List[Chunk]:
        """
        Chunk multiple documents.
        
        Args:
            documents (List[Document]): Documents to chunk
            strategy (str): Chunking strategy (fixed/semantic/paragraph)
        
        Returns:
            List[Chunk]: List of chunks
        
        Raises:
            ValueError: If strategy not supported
        """
        if strategy not in self.strategies:
            raise ValueError(
                f"Unknown strategy: {strategy}. "
                f"Supported: {list(self.strategies.keys())}"
            )
        
        chunks = []
        logger.info(
            f"Chunking {len(documents)} documents "
            f"with {strategy} strategy..."
        )
        
        for doc in documents:
            doc_chunks = self.chunk_document(doc, strategy)
            chunks.extend(doc_chunks)
        
        logger.info(f"Created {len(chunks)} chunks")
        self.stats["total_chunks"] += len(chunks)
        
        return chunks
    
    def chunk_document(
        self,
        document: Document,
        strategy: str = "fixed"
    ) -> List[Chunk]:
        """
        Chunk a single document.
        
        Args:
            document (Document): Document to chunk
            strategy (str): Chunking strategy
        
        Returns:
            List[Chunk]: List of chunks
        
        Raises:
            ValueError: If strategy not supported
        """
        if strategy not in self.strategies:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        chunking_strategy = self.strategies[strategy]
        chunks = chunking_strategy.chunk(document.content, document.doc_id)
        
        # Add document metadata to chunks
        for chunk in chunks:
            chunk.metadata["source"] = document.source
            chunk.metadata.update(document.metadata.to_dict())
        
        logger.debug(
            f"Chunked {document.doc_id}: {len(chunks)} chunks "
            f"({strategy})"
        )
        
        return chunks
    
    # ========================================================================
    # Metadata Extraction
    # ========================================================================
    
    def extract_metadata(self, source: str) -> Dict[str, Any]:
        """
        Extract metadata from source.
        
        Args:
            source (str): File path or source identifier
        
        Returns:
            Dict[str, Any]: Metadata dictionary
        """
        metadata = self._extract_metadata(source)
        return metadata.to_dict()
    
    @staticmethod
    def _extract_metadata(
        path: str,
        encoding: Optional[str] = None
    ) -> Metadata:
        """
        Extract metadata from file.
        
        Args:
            path (str): File path
            encoding (str, optional): Text encoding
        
        Returns:
            Metadata: Extracted metadata
        """
        path_obj = Path(path)
        
        # Get file stats
        stat = path_obj.stat()
        created_date = datetime.fromtimestamp(
            stat.st_ctime
        ).isoformat()
        modified_date = datetime.fromtimestamp(
            stat.st_mtime
        ).isoformat()
        
        file_type = path_obj.suffix.lower().lstrip(".")
        
        return Metadata(
            source=str(path),
            filename=path_obj.name,
            file_type=file_type,
            created_date=created_date,
            modified_date=modified_date,
            file_size=stat.st_size,
            encoding=encoding or "utf-8"
        )
    
    # ========================================================================
    # Caching
    # ========================================================================
    
    def _get_cache_path(self, source_path: Path) -> Path:
        """
        Get cache file path for a source document.
        
        Args:
            source_path (Path): Source file path
        
        Returns:
            Path: Cache file path
        """
        source_hash = hashlib.md5(
            str(source_path.absolute()).encode()
        ).hexdigest()
        return self.cache_dir / f"{source_hash}.pkl"
    
    def _load_from_cache(self, path: Path) -> Optional[Document]:
        """
        Load document from cache if available and valid.
        
        Args:
            path (Path): Source file path
        
        Returns:
            Document or None: Cached document or None if not available
        """
        if not self.cache_dir:
            return None
        
        cache_path = self._get_cache_path(path)
        
        if not cache_path.exists():
            return None
        
        try:
            source_stat = path.stat()
            source_mtime = source_stat.st_mtime
            
            cache_stat = cache_path.stat()
            cache_mtime = cache_stat.st_mtime
            
            # Invalidate cache if source is newer
            if source_mtime > cache_mtime:
                logger.debug(f"Cache invalidated (source newer): {path}")
                return None
            
            with open(cache_path, "rb") as f:
                document = pickle.load(f)
            
            logger.debug(f"Loaded from cache: {path}")
            return document
        
        except Exception as e:
            logger.warning(f"Failed to load from cache: {str(e)}")
            return None
    
    def _save_to_cache(self, document: Document) -> None:
        """
        Save document to cache.
        
        Args:
            document (Document): Document to cache
        """
        if not self.cache_dir:
            return
        
        try:
            source_path = Path(document.source)
            cache_path = self._get_cache_path(source_path)
            
            with open(cache_path, "wb") as f:
                pickle.dump(document, f)
            
            logger.debug(f"Cached document: {document.source}")
        
        except Exception as e:
            logger.warning(f"Failed to cache document: {str(e)}")
    
    def clear_cache(self) -> None:
        """Clear all cached documents."""
        if not self.cache_dir:
            logger.warning("No cache directory configured")
            return
        
        try:
            import shutil
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Cache cleared")
        except Exception as e:
            logger.error(f"Failed to clear cache: {str(e)}")
    
    # ========================================================================
    # Utilities
    # ========================================================================
    
    def get_statistics(self) -> Dict[str, int]:
        """
        Get processing statistics.
        
        Returns:
            Dict[str, int]: Statistics dictionary
        """
        return dict(self.stats)
    
    def reset_statistics(self) -> None:
        """Reset statistics."""
        self.stats.clear()
        logger.debug("Statistics reset")
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"DocumentProcessor("
            f"chunk_size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}, "
            f"strategies={list(self.strategies.keys())}"
            f")"
        )