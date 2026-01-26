"""
PDF Data Loader with Configurable Chunking Strategies
Supports multiple chunking approaches for optimal retrieval performance.
"""
import os
# Fix for Keras 3 compatibility with transformers
# Set environment variables but avoid importing tf_keras to prevent TensorFlow issues
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("USE_TF_KERAS", "1")
# Sentence-transformers will handle Keras compatibility internally

from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from sentence_transformers import SentenceTransformer
from typing import List, Optional
from dataclasses import dataclass
from enum import Enum


class ChunkingStrategy(Enum):
    """Available chunking strategies for document processing."""
    SMALL_CHUNKS = "small"  # For precise retrieval (chunk_size=500)
    MEDIUM_CHUNKS = "medium"  # Balanced approach (chunk_size=1000)
    LARGE_CHUNKS = "large"  # For context preservation (chunk_size=1500)
    SEMANTIC_CHUNKS = "semantic"  # Adaptive based on content (chunk_size=1000, higher overlap)


@dataclass
class ChunkingConfig:
    """Configuration for text chunking."""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    strategy: ChunkingStrategy = ChunkingStrategy.MEDIUM_CHUNKS


# Initialize sentence-transformers model for embeddings
# Using all-MiniLM-L6-v2 (384 dims) or all-mpnet-base-v2 (768 dims) for production
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # Fast and efficient, 384 dimensions
_embed_model = None


def get_embedding_model() -> SentenceTransformer:
    """Get or initialize the sentence-transformers embedding model."""
    global _embed_model
    if _embed_model is None:
        print(f"Loading embedding model: {EMBED_MODEL_NAME}")
        try:
            _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        except Exception as e:
            # If Keras 3 error, provide helpful message
            if "Keras 3" in str(e) or "tf-keras" in str(e):
                print("Warning: Keras compatibility issue detected.")
                print("If you see Keras 3 errors, try: pip uninstall keras && pip install 'keras<3.0'")
                raise
            raise
    return _embed_model


def get_chunking_strategy(strategy: ChunkingStrategy = ChunkingStrategy.MEDIUM_CHUNKS) -> ChunkingConfig:
    """
    Get chunking configuration based on strategy.
    
    Tuned strategies:
    - Small chunks: Better for precise fact retrieval, higher recall
    - Medium chunks: Balanced precision/recall, good for most use cases
    - Large chunks: Better for contextual understanding, higher precision
    - Semantic chunks: Adaptive overlap for better context continuity
    """
    strategies = {
        ChunkingStrategy.SMALL_CHUNKS: ChunkingConfig(
            chunk_size=500,
            chunk_overlap=100,
            strategy=ChunkingStrategy.SMALL_CHUNKS
        ),
        ChunkingStrategy.MEDIUM_CHUNKS: ChunkingConfig(
            chunk_size=1000,
            chunk_overlap=200,
            strategy=ChunkingStrategy.MEDIUM_CHUNKS
        ),
        ChunkingStrategy.LARGE_CHUNKS: ChunkingConfig(
            chunk_size=1500,
            chunk_overlap=300,
            strategy=ChunkingStrategy.LARGE_CHUNKS
        ),
        ChunkingStrategy.SEMANTIC_CHUNKS: ChunkingConfig(
            chunk_size=1000,
            chunk_overlap=250,  # Higher overlap for better context continuity
            strategy=ChunkingStrategy.SEMANTIC_CHUNKS
        ),
    }
    return strategies.get(strategy, strategies[ChunkingStrategy.MEDIUM_CHUNKS])


def load_and_chunk_pdf(
    path: str,
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.MEDIUM_CHUNKS
) -> List[str]:
    """
    Load PDF and chunk it using the specified strategy.
    
    Args:
        path: Path to PDF file
        chunking_strategy: Strategy to use for chunking
        
    Returns:
        List of text chunks
    """
    config = get_chunking_strategy(chunking_strategy)
    splitter = SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap
    )
    
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    
    print(f"Loaded PDF: {path}")
    print(f"Chunking strategy: {config.strategy.value}")
    print(f"Chunk size: {config.chunk_size}, Overlap: {config.chunk_overlap}")
    print(f"Generated {len(chunks)} chunks from {len(texts)} pages")
    
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings using sentence-transformers.
    
    Args:
        texts: List of text strings to embed
        
    Returns:
        List of embedding vectors
    """
    model = get_embedding_model()
    # sentence-transformers handles batching automatically
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()
