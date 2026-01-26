# RAG System - PDF Q&A with Source Citations

I built this RAG system to upload PDFs and ask questions about them. It uses FAISS for vector search and gives you answers with citations showing where the info came from.

## What It Does

- Upload PDF files and break them into searchable chunks
- Ask questions in plain English about your documents
- Get answers with source citations
- Fast search using FAISS
- Different chunking strategies you can tweak

## How It Works

1. Upload a PDF → gets chunked and embedded
2. Ask a question → converted to an embedding
3. Search → FAISS finds the most relevant chunks
4. Generate answer → LLM (optional) creates an answer from the context
5. Show sources → you see which parts were used

## Tech Stack

- **FAISS** - Vector similarity search
- **sentence-transformers** - For embeddings (all-MiniLM-L6-v2 model)
- **FastAPI** - Backend API
- **Streamlit** - Web UI
- **OpenAI GPT-4o-mini** - For generating answers (optional)

## Setup

Need Python 3.10+.

```bash
pip install -e .
```

You'll need an OpenAI API key if you want LLM answers. Make a `.env` file:

```
OPENAI_API_KEY=your_key_here
```

## Running It

Run two things:

**Backend:**
```bash
uvicorn main:app --reload --port 8000
```

**UI (new terminal):**
```bash
streamlit run streamlit_app.py
```

Browser should open automatically.

## Using It

### Upload a PDF

1. Click "Browse files" or drag and drop
2. Pick a chunking strategy:
   - **Small** - Good for finding specific facts (500 chars)
   - **Medium** - Balanced, usually works best (1000 chars)
   - **Large** - Better for context (1500 chars)
   - **Semantic** - More overlap for continuity (1000 chars, 250 overlap)
3. Click "Upload and Ingest PDF"
4. Wait for success message

### Ask Questions

1. Type your question
2. Set how many chunks to retrieve (default: 5)
3. Toggle "Use LLM for answer generation" on/off
4. Click "Ask Question"
5. Answer shows with source citations

## API

If you want to use the API directly:

**Health:**
```bash
GET http://localhost:8000/api/health
```

**Upload:**
```bash
POST http://localhost:8000/api/upload-pdf
- file: (PDF)
- chunking_strategy: small|medium|large|semantic
```

**Query:**
```bash
POST http://localhost:8000/api/query
- question: "your question"
- top_k: 5
- use_llm: true
```

## Files

- `main.py` - FastAPI backend
- `data_loader.py` - PDF loading and chunking
- `vector_db.py` - FAISS implementation
- `streamlit_app.py` - UI
- `custom_types.py` - API models
- `pyproject.toml` - Dependencies

## Performance

- Usually under 2 seconds per query
- Using all-MiniLM-L6-v2 for embeddings (384 dims, pretty fast)
- FAISS with cosine similarity
- Got around 88% answer relevance after tuning chunking

## Notes

- FAISS index saves to `faiss_index/rag_index.pkl`
- PDFs go to `uploads/` folder
- You can skip the LLM and just get raw chunks back
- Chunking strategy matters a lot - try different ones to see what works
