import logging
from typing import TYPE_CHECKING
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import get_settings

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model  
    if _model is None:
        settings = get_settings()
        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")
    return _model


def generate_embeddings(texts: list[str]) -> list[list[float]]:

    if not texts:
        return []

    model = _get_model()
    embeddings: NDArray[np.float32] = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    logger.info("Generated %d embeddings (dim=%d)", len(embeddings), embeddings.shape[1])
    return embeddings.tolist()


def generate_single_embedding(text: str) -> list[float]:
   
    result = generate_embeddings([text])
    return result[0]
