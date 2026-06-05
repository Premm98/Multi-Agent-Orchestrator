import pickle
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from config import KNOWLEDGE_DIR, RAG_INDICES_DIR, EMBED_MODEL, EMBED_DIM, RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP, DOMAIN_KNOWLEDGE
from logging_config.setup import get_logger

logger = get_logger("rag.indexer")


def _chunk_text(text: str, chunk_size: int = RAG_CHUNK_SIZE, overlap: int = RAG_CHUNK_OVERLAP) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk.strip())
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_domain_index(domain: str, knowledge_file: str, force: bool = False) -> None:
    index_dir = RAG_INDICES_DIR / domain
    index_file = index_dir / "index.faiss"
    chunks_file = index_dir / "chunks.pkl"

    if not force and index_file.exists() and chunks_file.exists():
        logger.info(f"Index already exists for domain '{domain}', skipping.")
        return

    index_dir.mkdir(parents=True, exist_ok=True)

    knowledge_path = Path(knowledge_file)
    if not knowledge_path.exists():
        logger.error(f"Knowledge file not found: {knowledge_file}")
        return

    logger.info(f"Building FAISS index for domain: {domain}")
    text = knowledge_path.read_text(encoding="utf-8")
    chunks = _chunk_text(text)
    logger.info(f"  {len(chunks)} chunks created from {knowledge_path.name}")

    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    index = faiss.IndexFlatL2(EMBED_DIM)
    index.add(embeddings)

    faiss.write_index(index, str(index_file))
    with open(chunks_file, "wb") as f:
        pickle.dump(chunks, f)

    logger.info(f"  Index saved: {index_file} ({index.ntotal} vectors)")


def build_all_indices(force: bool = False) -> None:
    logger.info("Building all domain RAG indices...")
    for domain, knowledge_file in DOMAIN_KNOWLEDGE.items():
        build_domain_index(domain, knowledge_file, force=force)
    logger.info("All indices built successfully.")


if __name__ == "__main__":
    build_all_indices(force=True)
