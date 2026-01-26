"""
Production RAG System with FastAPI Backend
Supports PDF upload, natural language Q&A with source citations using FAISS vector search.

Built by Dipak
"""
import os
# Fix for Keras 3 compatibility - must be set before any transformers imports
# Set environment variables but don't import tf_keras if TensorFlow has issues
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("USE_TF_KERAS", "1")
# Don't actually import tf_keras here to avoid TensorFlow dependency issues

import logging
import time
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import datetime
from pathlib import Path
from typing import Optional
from data_loader import load_and_chunk_pdf, embed_texts, ChunkingStrategy
from vector_db import FAISSStorage
from custom_types import RAQQueryResult, RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc

load_dotenv()

# Initialize FAISS storage
FAISS_STORAGE = FAISSStorage(index_path="faiss_index/rag_index.pkl", dimension=384)

# FastAPI app
app = FastAPI(
    title="RAG System API",
    description="Production-ready RAG system with PDF upload and Q&A with source citations using FAISS vector search",
    version="1.0.0",
    contact={
        "name": "Dipak"
    }
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inngest client (optional, for async workflows)
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

# Direct FastAPI endpoints for resume alignment
@app.post("/api/upload-pdf", response_model=dict)
async def upload_pdf(
    file: UploadFile = File(...),
    chunking_strategy: str = "medium"
):
    """
    Upload and ingest a PDF file into the vector store.
    
    Args:
        file: PDF file to upload
        chunking_strategy: One of 'small', 'medium', 'large', 'semantic'
    
    Returns:
        Dict with ingestion status and chunk count
    """
    start_time = time.time()
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    # Save uploaded file
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Map strategy string to enum
    strategy_map = {
        "small": ChunkingStrategy.SMALL_CHUNKS,
        "medium": ChunkingStrategy.MEDIUM_CHUNKS,
        "large": ChunkingStrategy.LARGE_CHUNKS,
        "semantic": ChunkingStrategy.SEMANTIC_CHUNKS,
    }
    strategy = strategy_map.get(chunking_strategy, ChunkingStrategy.MEDIUM_CHUNKS)
    
    # Load and chunk PDF
    chunks = load_and_chunk_pdf(str(file_path), chunking_strategy=strategy)
    
    if not chunks:
        raise HTTPException(status_code=400, detail="No text found in PDF")
    
    # Generate embeddings
    embeddings = embed_texts(chunks)
    
    # Prepare data for FAISS
    source_id = file.filename
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
    payloads = [
        {"source": source_id, "text": chunks[i], "chunk_index": i}
        for i in range(len(chunks))
    ]
    
    # Upsert to FAISS
    FAISS_STORAGE.upsert(ids, embeddings, payloads)
    
    processing_time = time.time() - start_time
    
    return {
        "status": "success",
        "source_id": source_id,
        "chunks_ingested": len(chunks),
        "processing_time_seconds": round(processing_time, 2),
        "chunking_strategy": chunking_strategy
    }


@app.post("/api/query", response_model=RAQQueryResult)
async def query_pdf(
    question: str,
    top_k: int = 5,
    use_llm: bool = True
):
    """
    Query the RAG system with a natural language question.
    
    Args:
        question: The question to ask
        top_k: Number of chunks to retrieve (default: 5)
        use_llm: Whether to use LLM for answer generation (default: True)
    
    Returns:
        Answer with source citations and metadata
    """
    start_time = time.time()
    
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    # Generate query embedding
    query_embedding = embed_texts([question])[0]
    
    # Search in FAISS
    search_results = FAISS_STORAGE.search(query_embedding, top_k=top_k)
    contexts = search_results["contexts"]
    sources = search_results["sources"]
    
    if not contexts:
        return RAQQueryResult(
            answer="No relevant information found in the documents.",
            sources=[],
            num_contexts=0
        )
    
    # Generate answer using LLM if requested
    if use_llm:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            context_block = "\n\n".join([f"[Source {i+1}] {c}" for i, c in enumerate(contexts)])
            prompt = f"""Use the following context passages to answer the question. 
Cite sources using [Source N] format where N corresponds to the passage number.

Context passages:
{context_block}

Question: {question}

Answer concisely using the context above. Always cite your sources using [Source N] format."""
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You answer questions using only the provided context. Always cite sources."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1024,
                temperature=0.2
            )
            
            answer = response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"LLM error: {e}")
            # Fallback to simple context concatenation
            answer = f"Based on the retrieved context: {contexts[0][:500]}..."
    else:
        # Return top context as answer
        answer = contexts[0]
    
    # Format sources with citations
    formatted_sources = [f"{i+1}. {source}" for i, source in enumerate(sources)]
    
    processing_time = time.time() - start_time
    logging.info(f"Query processed in {processing_time:.2f}s")
    
    return RAQQueryResult(
        answer=answer,
        sources=formatted_sources,
        num_contexts=len(contexts),
        processing_time_seconds=round(processing_time, 2)
    )


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    try:
        total_vectors = FAISS_STORAGE.index.ntotal if FAISS_STORAGE.index is not None else 0
    except:
        total_vectors = 0
    
    return {
        "status": "healthy",
        "vector_store": "FAISS",
        "embedding_model": "sentence-transformers",
        "total_vectors": total_vectors
    }


# Inngest functions (optional, for async workflows)
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    throttle=inngest.Throttle(
        count=2, period=datetime.timedelta(minutes=1)
    ),
    rate_limit=inngest.RateLimit(
        limit=1,
        period=datetime.timedelta(hours=4),
        key="event.data.source_id",
    ),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        strategy_str = ctx.event.data.get("chunking_strategy", "medium")
        strategy_map = {
            "small": ChunkingStrategy.SMALL_CHUNKS,
            "medium": ChunkingStrategy.MEDIUM_CHUNKS,
            "large": ChunkingStrategy.LARGE_CHUNKS,
            "semantic": ChunkingStrategy.SEMANTIC_CHUNKS,
        }
        strategy = strategy_map.get(strategy_str, ChunkingStrategy.MEDIUM_CHUNKS)
        chunks = load_and_chunk_pdf(pdf_path, chunking_strategy=strategy)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        FAISS_STORAGE.upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]
        found = FAISS_STORAGE.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini"
    )

    res = await ctx.step.ai.infer(
        "llm-answer",
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content}
            ]
        }
    )

    answer = res["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}


# Mount Inngest (optional)
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
