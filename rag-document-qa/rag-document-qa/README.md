# RAG Document QA Pipeline

A **production-grade Retrieval-Augmented Generation (RAG)** system for enterprise document question-answering, built with LangChain, FAISS, and FastAPI.

## Architecture

```
User Question
      │
      ▼
 FastAPI Backend
      │
      ▼
 FAISS Vector Store ──── Embedding Model (OpenAI)
      │                  (text-embedding-3-small)
      │ top-k chunks
      ▼
  LLM (GPT-3.5-turbo)
      │
      ▼
  Answer + Sources + Token Usage
```

## Features

- **Document Ingestion**: Upload PDF or TXT files; auto-chunked and indexed into FAISS
- **Semantic Retrieval**: Cosine similarity search over dense embeddings
- **LLM Answer Generation**: Grounded responses with source attribution
- **Cost Tracking**: Per-query token usage and cost logging
- **Chunking Strategy**: `RecursiveCharacterTextSplitter` with overlap to preserve cross-chunk context
- **Graceful Degradation**: Handles empty vector stores, unsupported file types, and LLM errors
- **Docker Ready**: Single-command containerized deployment

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI |
| RAG Orchestration | LangChain |
| Vector Store | FAISS (faiss-cpu) |
| Embeddings | OpenAI text-embedding-3-small |
| LLM | GPT-3.5-turbo |
| Document Loader | PyPDF, TextLoader |
| Testing | pytest |
| Containerization | Docker |

## Getting Started

### 1. Clone and Setup

```bash
git clone https://github.com/sravya1605/rag-document-qa.git
cd rag-document-qa

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the API

```bash
uvicorn app.main:app --reload
```

API is live at `http://localhost:8000`  
Swagger docs at `http://localhost:8000/docs`

### 4. Docker Deployment

```bash
docker build -t rag-qa-api .
docker run -p 8000:8000 --env-file .env rag-qa-api
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| GET | `/health` | Health check |
| POST | `/ingest` | Upload and index a document |
| POST | `/query` | Ask a question against indexed docs |
| DELETE | `/reset` | Clear the vector store |

### Example Usage

**Ingest a document:**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@company_policy.pdf"
```

**Query the document:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the leave policy?", "top_k": 3}'
```

**Response:**
```json
{
  "question": "What is the leave policy?",
  "answer": "Employees are entitled to 18 days of paid leave per year...",
  "sources": ["company_policy.pdf"],
  "tokens_used": 412
}
```

## Running Tests

```bash
pytest tests/ -v
```

## Cost Optimization Strategy

- **Small embedding model**: `text-embedding-3-small` costs ~5x less than `text-embedding-ada-002`
- **Chunking overlap**: Reduces redundant re-retrieval with 100-token overlap
- **Token capping**: `MAX_TOKENS=512` on LLM responses prevents runaway costs
- **FAISS local**: No external vector DB API calls; zero vector store cost

## Project Structure

```
rag-document-qa/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app & routes
│   ├── rag_pipeline.py  # Core RAG logic
│   └── config.py        # Pydantic settings
├── tests/
│   └── test_rag.py      # Unit & API tests
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```
