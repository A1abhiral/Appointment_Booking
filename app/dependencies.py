import logging
from collections.abc import AsyncGenerator
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import Depends

from app.config import Settings, get_settings
from app.db.session import get_session_factory

logger = logging.getLogger(__name__)

_redis_client: aioredis.Redis | None = None


async def get_redis_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> aioredis.Redis:
    
    global _redis_client  
    if _redis_client is None:
        _redis_client = aioredis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
        )
        logger.info("Redis client connected to %s", settings.REDIS_URL)
    return _redis_client


async def get_db_session() -> AsyncGenerator:
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
        finally:
            await session.close()
