import logging
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.dependencies import get_db_session, get_redis_client
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag_pipeline import run_rag_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "",
    response_model=ChatResponse,
)
async def chat(
    request: ChatRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    redis_client: Annotated[aioredis.Redis, Depends(get_redis_client)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
) -> ChatResponse:
    logger.info("Chat request — session=%s, query='%s'", request.session_id, request.query[:80])

    response = await run_rag_pipeline(
        session_id=request.session_id,
        query=request.query,
        settings=settings,
        redis_client=redis_client,
        db=db,
    )

    return response
