import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.ingestion import router as ingestion_router
from app.config import get_settings
from app.db.session import Base, get_engine
from app.services.vector_store import ensure_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application startup / shutdown lifecycle."""
    settings = get_settings()

    # Startup 
    logger.info("Starting RAG PalmMind...")

    # 1. Create database tables
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ready.")

    # 2. Ensure Pinecone index exists 
    try:
        ensure_index(settings)
        logger.info(" Pinecone index ready.")
    except Exception as exc:
        logger.warning(" Pinecone setup failed: %s — ingestion will fail until resolved.", exc)

    # 3. Verify Redis connection 
    try:
        r = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
        await r.ping()
        await r.aclose()
        logger.info("Redis connection verified.")
    except Exception:
        logger.warning(
            " Redis not reachable at %s — chat memory will fail at runtime. "
            "Install Redis or run: docker run -d -p 6379:6379 redis:latest",
            settings.REDIS_URL,
        )

    logger.info("  RAG PalmMind is ready.  Docs → http://localhost:8000/docs")

    yield

    #  Shutdown 
    logger.info(" Shutting down RAG PalmMind...")
    await engine.dispose()


#  App factory 

app = FastAPI(
    title="RAG PalmMind",
    description=(
        "Production-grade Conversational RAG backend with document ingestion, "
        "multi-turn chat memory, and interview booking capabilities."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(ingestion_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "healthy", "service": "RAG PalmMind"}
