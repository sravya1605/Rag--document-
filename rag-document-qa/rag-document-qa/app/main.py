"""
RAG-Based Document QA Pipeline
FastAPI backend with LangChain + FAISS vector store
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
import logging

from app.rag_pipeline import RAGPipeline
from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

rag_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_pipeline
    logger.info("Initializing RAG Pipeline...")
    rag_pipeline = RAGPipeline()
    logger.info("RAG Pipeline ready.")
    yield
    logger.info("Shutting down RAG Pipeline.")


app = FastAPI(
    title="RAG Document QA API",
    description="Production-grade Retrieval-Augmented Generation pipeline for enterprise document Q&A",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    tokens_used: int


class IngestResponse(BaseModel):
    message: str
    chunks_indexed: int
    document_name: str


@app.get("/")
def root():
    return {
        "message": "RAG Document QA API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "vector_store_ready": rag_pipeline is not None and rag_pipeline.is_ready(),
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """
    Upload and ingest a PDF or TXT document into the vector store.
    Chunks the document and indexes embeddings into FAISS.
    """
    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(
            status_code=400, detail="Only .pdf and .txt files are supported."
        )

    try:
        content = await file.read()
        chunks_indexed = rag_pipeline.ingest_document(
            content=content, filename=file.filename
        )
        return IngestResponse(
            message="Document ingested successfully.",
            chunks_indexed=chunks_indexed,
            document_name=file.filename,
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the ingested documents using RAG.
    Retrieves top-k relevant chunks and generates an LLM answer.
    """
    if not rag_pipeline.is_ready():
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. Please upload a document first.",
        )

    try:
        result = rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


@app.delete("/reset")
def reset_vector_store():
    """Clear all indexed documents from the vector store."""
    rag_pipeline.reset()
    return {"message": "Vector store cleared successfully."}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
