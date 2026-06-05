import pickle
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from config import RAG_INDICES_DIR, EMBED_MODEL
from logging_config.setup import get_logger

logger = get_logger("rag.loader")

# Module-level cache: {domain: (faiss.Index, list[str])}
_index_cache: dict = {}
_embed_model: SentenceTransformer = None


def get_embedding_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        logger.info(f"Loading embedding model: {EMBED_MODEL}")
        _embed_model = SentenceTransformer(EMBED_MODEL)
        logger.info("Embedding model loaded.")
    return _embed_model


def load_index(domain: str) -> tuple:
    if domain in _index_cache:
        return _index_cache[domain]

    index_dir = RAG_INDICES_DIR / domain
    index_file = index_dir / "index.faiss"
    chunks_file = index_dir / "chunks.pkl"

    if not index_file.exists() or not chunks_file.exists():
        logger.warning(f"Index not found for domain '{domain}'. Run rag/indexer.py first.")
        return None, []

    logger.info(f"Loading FAISS index for domain: {domain}")
    index = faiss.read_index(str(index_file))
    with open(chunks_file, "rb") as f:
        chunks = pickle.load(f)

    _index_cache[domain] = (index, chunks)
    logger.info(f"Loaded index for '{domain}': {index.ntotal} vectors, {len(chunks)} chunks")
    return index, chunks


def search(domain: str, query: str, k: int = 4) -> list:
    index, chunks = load_index(domain)
    if index is None or not chunks:
        return []

    model = get_embedding_model()
    query_embedding = model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_embedding, k)

    results = []
    for i, idx in enumerate(indices[0]):
        if idx >= 0 and idx < len(chunks):
            results.append({"chunk": chunks[idx], "distance": float(distances[0][i])})

    return results


def preload_all_indices() -> None:
    from config import VALID_DOMAINS
    model = get_embedding_model()
    for domain in VALID_DOMAINS:
        load_index(domain)
