import logging
import uuid
from dataclasses import dataclass

from pinecone import Pinecone, ServerlessSpec

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_pinecone_client: Pinecone | None = None
_index = None


def _get_client(settings: Settings | None = None) -> Pinecone:
    global _pinecone_client  # noqa: PLW0603
    if _pinecone_client is None:
        s = settings or get_settings()
        _pinecone_client = Pinecone(api_key=s.PINECONE_API_KEY)
        logger.info("Pinecone client initialised.")
    return _pinecone_client


def _get_index(settings: Settings | None = None):
    global _index  
    if _index is None:
        s = settings or get_settings()
        client = _get_client(s)
        _index = client.Index(s.PINECONE_INDEX_NAME)
        logger.info("Connected to Pinecone index: %s", s.PINECONE_INDEX_NAME)
    return _index


def ensure_index(settings: Settings | None = None) -> None:
    s = settings or get_settings()
    client = _get_client(s)

    existing = [idx.name for idx in client.list_indexes()]
    if s.PINECONE_INDEX_NAME in existing:
        logger.info("Pinecone index '%s' already exists.", s.PINECONE_INDEX_NAME)
        return

    logger.info(
        s.PINECONE_INDEX_NAME,
        s.EMBEDDING_DIMENSION,
    )
    client.create_index(
        name=s.PINECONE_INDEX_NAME,
        dimension=s.EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud=s.PINECONE_CLOUD,
            region=s.PINECONE_REGION,
        ),
    )
    logger.info("Pinecone index '%s' created.", s.PINECONE_INDEX_NAME)


#  Data operations

def upsert_chunks(
    chunks: list[str],
    embeddings: list[list[float]],
    document_id: int,
    filename: str,
    namespace: str = "",
    batch_size: int = 100,
) -> int:
    
    index = _get_index()
    vectors: list[dict] = []

    for chunk, embedding in zip(chunks, embeddings, strict=True):
        vec_id = str(uuid.uuid4())
        vectors.append({
            "id": vec_id,
            "values": embedding,
            "metadata": {
                "text": chunk,
                "document_id": document_id,
                "filename": filename,
            },
        })

    total = 0
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i: i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)
        total += len(batch)

    logger.info("Upserted %d vectors for document '%s' (id=%d)", total, filename, document_id)
    return total


@dataclass
class SearchResult:
    """A single search hit from Pinecone."""

    text: str
    score: float
    document_id: int | None
    filename: str | None


def search(
    query_embedding: list[float],
    top_k: int = 5,
    namespace: str = "",
) -> list[SearchResult]:

    index = _get_index()

    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        include_values=False,
    )

    results: list[SearchResult] = []
    for match in response.get("matches", []):
        meta = match.get("metadata", {})
        results.append(
            SearchResult(
                text=meta.get("text", ""),
                score=float(match.get("score", 0.0)),
                document_id=meta.get("document_id"),
                filename=meta.get("filename"),
            )
        )

    logger.info("Search returned %d results (top_k=%d)", len(results), top_k)
    return results
