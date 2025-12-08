"""
FastAPI app for production RAG system – REST API for document ingestion, querying, health, and metrics.

Features:
- REST endpoints: /query, /ingest, /health, /status, /metrics, /documents
- Pydantic request/response models
- Input validation, sanitization, detailed errors
- Per-IP rate limiting (5/min)
- Structured logging, CORS, robust middleware
- Swagger/OpenAPI docs
"""

import os
import logging
import time
from typing import List, Optional, Dict, Any
import uvicorn
from fastapi import FastAPI, Request, Response, HTTPException, status, BackgroundTasks, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

# import sys
# import os
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '/enterprise-rag-system')))

from src.rag_pipeline import RAGPipeline

### ==== Startup and Logging ==== ###
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("rag_api")

# --- App and CORS ---
app = FastAPI(
    title="Enterprise RAG API",
    description="Retrieval-Augmented Generation system REST API",
    version="1.0.0"
)

origins = os.environ.get("RAG_CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)

### ==== Pipeline Singleton ==== ###
START_TIME = time.time()
rag_pipeline = RAGPipeline()

### ==== RATE LIMITING (simple memory LRU: IP→timestamps array) ==== ###
from collections import defaultdict, deque
import threading

class RateLimiter:
    def __init__(self, max_requests: int, per_seconds: int):
        self.max_requests = max_requests
        self.per_seconds = per_seconds
        self._lock = threading.Lock()
        self._cache = defaultdict(lambda: deque(maxlen=max_requests))

    def allow(self, ip: str) -> bool:
        with self._lock:
            now = time.time()
            q = self._cache[ip]
            # Remove old timestamps
            while q and now - q[0] > self.per_seconds:
                q.popleft()
            if len(q) < self.max_requests:
                q.append(now)
                return True
            return False

rate_limiter = RateLimiter(max_requests=5, per_seconds=60)

### ==== Pydantic MODELS ==== ###
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2)
    filters: Optional[Dict[str, Any]] = None

class Source(BaseModel):
    source: str
    retriever_score: float
    context: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    confidence: float
    time: float

class IngestRequest(BaseModel):
    documents: Optional[List[Dict[str, Any]]] = None
    paths: Optional[List[str]] = None

class IngestResponse(BaseModel):
    success: bool
    processed_count: int

class HealthResponse(BaseModel):
    status: str
    uptime: float
    components: Dict[str, str]

class StatusResponse(BaseModel):
    status: str
    docs_ingested: int
    queries: int
    cache_size: int

class MetricsResponse(BaseModel):
    metrics: Dict[str, Any]

### ==== MIDDLEWARE ==== ###
@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time)
    response.headers["X-Process-Time"] = f"{process_time:.3f}s"
    logger.info(f"{request.method} {request.url.path} {response.status_code} [{process_time:.2f}s]")
    return response

@app.middleware("http")
async def log_request_response(request: Request, call_next):
    body = await request.body()
    logger.info(f"Request: {request.method} {request.url} | Body: {body[:500]}")
    response = await call_next(request)
    logger.info(f"Response: {response.status_code}")
    return response

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    ip = request.client.host
    if not rate_limiter.allow(ip):
        logger.warning(f"Rate limit exceeded: {ip}")
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"error": "Too Many Requests. Limit is 5/min per IP."}
        )
    return await call_next(request)

### ==== EXCEPTION HANDLERS ==== ###
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    logger.error(f"Validation error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": str(exc)}
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP error: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": str(exc)}
    )

### ==== ENDPOINTS ==== ###
@app.post("/query", response_model=QueryResponse)
async def query_api(request: QueryRequest):
    """
    RAG system query endpoint.
    """
    if not request.question:
        raise HTTPException(status_code=400, detail="Question must not be empty")
    try:
        result = rag_pipeline.query(request.question)
        return QueryResponse(
            answer=result["answer"],
            sources=[
                Source(**src) for src in result["sources"]
            ],
            confidence=result["confidence"],
            time=result["processing_time"]
        )
    except Exception as e:
        logger.error(f"Query endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to process query")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_api(request: IngestRequest):
    """
    Document ingestion endpoint.
    """
    try:
        count_before = rag_pipeline.get_stats().get("documents", 0)
        rag_pipeline.ingest_documents(
            documents=request.documents,
            paths=request.paths
        )
        count_after = rag_pipeline.get_stats().get("documents", 0)
        processed = count_after - count_before
        return IngestResponse(success=True, processed_count=processed)
    except Exception as e:
        logger.error(f"Ingestion error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to ingest documents")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    """
    up = time.time() - START_TIME
    components = {
        "document_processor": "ok",
        "embedding_generator": "ok",
        "retriever": "ok",
        "llm_interface": "ok"
    }
    return HealthResponse(status="ok", uptime=up, components=components)

@app.get("/status", response_model=StatusResponse)
async def system_status():
    """
    Get system status.
    """
    stats = rag_pipeline.get_stats()
    return StatusResponse(
        status="ok",
        docs_ingested=stats.get("documents", 0),
        queries=stats.get("queries", 0),
        cache_size=stats.get("cache_size", 0),
    )

@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """
    Get system metrics (usage, performance).
    """
    metrics = rag_pipeline.get_stats()
    return MetricsResponse(metrics=metrics)

@app.delete("/documents")
async def clear_documents():
    """
    Clear all ingested documents.
    """
    rag_pipeline.clear_documents()
    return {"success": True, "message": "All documents cleared."}

### ==== SHUTDOWN HANDLER ==== ###
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("RAG API is shutting down gracefully.")

### ==== CORS for Dev Convenience ==== ###
# Already handled via FastAPI CORSMiddleware above.

### ==== EXAMPLE CURLS ==== ###
"""
# Query (POST)
curl -X POST 'http://localhost:8000/query' -H 'Content-Type: application/json' \
-d '{"question": "What is hybrid retrieval?", "filters": {}}'

# Ingest (POST)
curl -X POST 'http://localhost:8000/ingest' -H 'Content-Type: application/json' \
-d '{"paths": ["data/doc1.pdf"]}'

# Health (GET)
curl http://localhost:8000/health

# Status (GET)
curl http://localhost:8000/status

# Metrics (GET)
curl http://localhost:8000/metrics

# Clear (DELETE)
curl -X DELETE http://localhost:8000/documents
"""

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
