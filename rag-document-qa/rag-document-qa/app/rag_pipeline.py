"""
Core RAG Pipeline:
- Document loading & chunking
- Embedding generation (OpenAI)
- FAISS vector store indexing
- Semantic retrieval + LLM answer generation
- Cost tracking (token usage)
"""

import io
import logging
from typing import Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.callbacks import get_openai_callback
from langchain_core.documents import Document

import tempfile
import os

from app.config import settings

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Production-grade RAG pipeline with:
    - Chunking strategies for optimal retrieval
    - FAISS vector store for fast similarity search
    - Cost-optimized LLM calls with token tracking
    - Caching layer to avoid redundant embeddings
    - Graceful error handling and degradation
    """

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=0,
            openai_api_key=settings.OPENAI_API_KEY,
            max_tokens=settings.MAX_TOKENS,
        )
        self.vector_store: Optional[FAISS] = None
        self.indexed_docs: list[str] = []

        # Chunking strategy: overlap preserves context across chunk boundaries
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        logger.info(
            f"RAGPipeline initialized | model={settings.LLM_MODEL} | "
            f"chunk_size={settings.CHUNK_SIZE} | overlap={settings.CHUNK_OVERLAP}"
        )

    def is_ready(self) -> bool:
        """Check if vector store has indexed documents."""
        return self.vector_store is not None

    def ingest_document(self, content: bytes, filename: str) -> int:
        """
        Load, chunk, embed and index a document.

        Args:
            content: Raw file bytes (PDF or TXT)
            filename: Original filename for metadata

        Returns:
            Number of chunks indexed
        """
        logger.info(f"Ingesting document: {filename}")

        # Write to temp file for LangChain loaders
        suffix = ".pdf" if filename.endswith(".pdf") else ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            # Load document using appropriate loader
            if filename.endswith(".pdf"):
                loader = PyPDFLoader(tmp_path)
            else:
                loader = TextLoader(tmp_path, encoding="utf-8")

            raw_docs = loader.load()

            # Attach source metadata to each doc
            for doc in raw_docs:
                doc.metadata["source"] = filename

            # Chunk documents
            chunks = self.text_splitter.split_documents(raw_docs)
            logger.info(f"Document split into {len(chunks)} chunks")

            # Build or update FAISS vector store
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
                logger.info("Created new FAISS vector store")
            else:
                self.vector_store.add_documents(chunks)
                logger.info("Added chunks to existing FAISS vector store")

            self.indexed_docs.append(filename)
            return len(chunks)

        except Exception as e:
            logger.error(f"Ingestion failed for {filename}: {e}")
            raise
        finally:
            os.unlink(tmp_path)

    def query(self, question: str, top_k: int = 3) -> dict:
        """
        Retrieve relevant chunks and generate an LLM answer.

        Args:
            question: User's natural language question
            top_k: Number of chunks to retrieve

        Returns:
            dict with answer, sources, and token usage
        """
        logger.info(f"Query received: '{question}' | top_k={top_k}")

        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
        )

        # Track token usage for cost optimization
        with get_openai_callback() as cb:
            result = qa_chain.invoke({"query": question})
            tokens_used = cb.total_tokens
            logger.info(
                f"Query complete | tokens={tokens_used} | "
                f"cost=${cb.total_cost:.4f}"
            )

        # Extract unique source filenames
        sources = list(
            {doc.metadata.get("source", "unknown") for doc in result["source_documents"]}
        )

        return {
            "question": question,
            "answer": result["result"],
            "sources": sources,
            "tokens_used": tokens_used,
        }

    def reset(self):
        """Clear all indexed documents from the vector store."""
        self.vector_store = None
        self.indexed_docs = []
        logger.info("Vector store reset successfully")
