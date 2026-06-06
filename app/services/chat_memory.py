import json
import logging
import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

WINDOW_SIZE: int = 20         
SESSION_TTL: int = 3600       


async def add_message(
    client: aioredis.Redis,
    session_id: str,
    role: str,
    content: str,
) -> None:
 
    key = f"chat:history:{session_id}"
    message = json.dumps({"role": role, "content": content})

    await client.rpush(key, message)
    await client.ltrim(key, -(WINDOW_SIZE * 2), -1)
    await client.expire(key, SESSION_TTL)

    logger.debug("Added %s message to session %s", role, session_id)


async def get_history(
    client: aioredis.Redis,
    session_id: str,
) -> list[dict[str, str]]:
 
    key = f"chat:history:{session_id}"
    raw_messages: list[bytes | str] = await client.lrange(key, 0, -1)

    history: list[dict[str, str]] = []
    for raw in raw_messages:
        try:
            msg = json.loads(raw)
            history.append(msg)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Skipping malformed message in session %s", session_id)

    logger.debug("Retrieved %d messages for session %s", len(history), session_id)
    return history


async def clear_history(
    client: aioredis.Redis,
    session_id: str,
) -> None:
    
    key = f"chat:history:{session_id}"
    await client.delete(key)
    logger.info("Cleared history for session %s", session_id)
