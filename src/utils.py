# enterprise-rag-system/src/utils.py
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache, wraps
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

def make_request_id() -> str:
    return str(uuid.uuid4())

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def clean_text(text: str) -> str:
    # basic normalization; add more as needed
    text = text.replace("\x00", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text

def split_sentences(text: str, boundary_regex: str) -> List[str]:
    parts = re.split(boundary_regex, text)
    # rebuild with separators lost by split; simple approach
    sentences = []
    accum = ""
    for p in parts:
        if not p:
            continue
        if accum:
            sentence = (accum + " " + p).strip()
            sentences.append(sentence)
            accum = ""
        else:
            accum = p
    if accum:
        sentences.append(accum.strip())
    return [s for s in sentences if s]

def sliding_window(tokens: List[str], size: int, overlap: int) -> List[List[str]]:
    if size <= 0:
        return []
    step = max(1, size - overlap)
    out = []
    for i in range(0, len(tokens), step):
        chunk = tokens[i:i+size]
        if not chunk:
            break
        out.append(chunk)
        if i + size >= len(tokens):
            break
    return out

def json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

def timed(func):
    """Decorator to measure execution time in milliseconds."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            setattr(wrapper, "_last_ms", (time.perf_counter() - t0) * 1000.0)
    return wrapper
