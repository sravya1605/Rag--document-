"""
Unit & integration tests for RAG pipeline.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from app.rag_pipeline import RAGPipeline


class TestRAGPipeline:

    def test_is_ready_false_on_init(self):
        """Vector store should be None before any document is ingested."""
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            pipeline = RAGPipeline()
            assert pipeline.is_ready() is False

    def test_reset_clears_vector_store(self):
        """Reset should clear vector store and indexed docs list."""
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            pipeline = RAGPipeline()
            pipeline.vector_store = MagicMock()
            pipeline.indexed_docs = ["file.txt"]
            pipeline.reset()
            assert pipeline.vector_store is None
            assert pipeline.indexed_docs == []

    def test_chunking_strategy_config(self):
        """Chunk size and overlap should match settings."""
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            pipeline = RAGPipeline()
            assert pipeline.text_splitter._chunk_size == 800
            assert pipeline.text_splitter._chunk_overlap == 100


class TestAPIEndpoints:

    def test_health_check(self):
        """Health endpoint should return healthy status."""
        from fastapi.testclient import TestClient
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            from app.main import app
            client = TestClient(app)
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert data["status"] == "healthy"

    def test_root_endpoint(self):
        """Root endpoint should return API info."""
        from fastapi.testclient import TestClient
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            from app.main import app
            client = TestClient(app)
            response = client.get("/")
            assert response.status_code == 200

    def test_query_without_ingestion_returns_400(self):
        """Querying before ingestion should return 400 Bad Request."""
        from fastapi.testclient import TestClient
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            from app.main import app
            client = TestClient(app)
            response = client.post("/query", json={"question": "What is this about?"})
            assert response.status_code == 400

    def test_ingest_invalid_file_type_returns_400(self):
        """Uploading a non-PDF/TXT file should return 400."""
        from fastapi.testclient import TestClient
        with patch("app.rag_pipeline.OpenAIEmbeddings"), \
             patch("app.rag_pipeline.ChatOpenAI"):
            from app.main import app
            client = TestClient(app)
            response = client.post(
                "/ingest",
                files={"file": ("test.csv", b"col1,col2\n1,2", "text/csv")},
            )
            assert response.status_code == 400
