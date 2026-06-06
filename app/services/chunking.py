import logging
import re
from typing import Literal
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

ChunkStrategyType = Literal["recursive", "semantic"]


#  Strategy 1 Recursive Character Chunking
_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]


def _recursive_split(
    text: str,
    chunk_size: int,
    separators: list[str],
) -> list[str]:
    
    if not text or len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0]
    remaining_seps = separators[1:] if len(separators) > 1 else separators

    if sep == "":
        # Final fallback — hard character split
        return [text[i: i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    chunks: list[str] = []
    current = ""

    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # If single part exceeds limit, recurse with next separator
            if len(part) > chunk_size:
                chunks.extend(_recursive_split(part, chunk_size, remaining_seps))
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current)

    return chunks


def recursive_character_chunk(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[str]:
    
    raw_chunks = _recursive_split(text, chunk_size, _SEPARATORS)

    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return [c.strip() for c in raw_chunks if c.strip()]

    # Apply overlap
    overlapped: list[str] = []
    for idx, chunk in enumerate(raw_chunks):
        if idx == 0:
            overlapped.append(chunk.strip())
        else:
            prev = raw_chunks[idx - 1]
            overlap_text = prev[-chunk_overlap:] if len(prev) >= chunk_overlap else prev
            overlapped.append(f"{overlap_text}{chunk}".strip())

    return [c for c in overlapped if c]


#  Strategy 2  Semantic Chunking

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries."""
    sentences = _SENTENCE_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def _cosine_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def semantic_chunk(
    text: str,
    embeddings_fn: "callable",  # type: ignore[valid-type]
    threshold_percentile: int = 85,
) -> list[str]:
    
    sentences = _split_sentences(text)

    if len(sentences) <= 1:
        return [text.strip()] if text.strip() else []

    # Embed all sentences in a single batch
    embeddings = np.array(embeddings_fn(sentences), dtype=np.float32)

    # Consecutive cosine similarities
    similarities: list[float] = []
    for i in range(len(embeddings) - 1):
        sim = _cosine_similarity(embeddings[i], embeddings[i + 1])
        similarities.append(sim)

    if not similarities:
        return [text.strip()]

    # Threshold = percentile of similarity distribution
    threshold = float(np.percentile(similarities, 100 - threshold_percentile))

    # Build chunks at breakpoints
    chunks: list[str] = []
    current_sentences: list[str] = [sentences[0]]

    for i, sim in enumerate(similarities):
        if sim < threshold:
            # Breakpoint — flush current group
            chunks.append(" ".join(current_sentences))
            current_sentences = [sentences[i + 1]]
        else:
            current_sentences.append(sentences[i + 1])

    # Flush remaining
    if current_sentences:
        chunks.append(" ".join(current_sentences))

    logger.info(
        "Semantic chunking produced %d chunks from %d sentences (threshold=%.4f)",
        len(chunks),
        len(sentences),
        threshold,
    )
    return [c for c in chunks if c.strip()]


#  Factory

def chunk_text(
    text: str,
    strategy: ChunkStrategyType,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    embeddings_fn: "callable | None" = None,  # type: ignore[valid-type]
    threshold_percentile: int = 85,
) -> list[str]:
   
    if strategy == "recursive":
        return recursive_character_chunk(text, chunk_size, chunk_overlap)

    if strategy == "semantic":
        if embeddings_fn is None:
            raise ValueError("embeddings_fn is required for semantic chunking.")
        return semantic_chunk(text, embeddings_fn, threshold_percentile)

    raise ValueError(f"Unknown chunking strategy: '{strategy}'")
