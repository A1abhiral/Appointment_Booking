import logging

import redis.asyncio as aioredis
from huggingface_hub import InferenceClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.schemas.booking import BookingInfo
from app.schemas.chat import ChatResponse, SourceChunk
from app.services import chat_memory
from app.services.booking import (
    BOOKING_SYSTEM_PROMPT,
    parse_booking_from_response,
    process_booking,
    strip_booking_block,
)
from app.services.embedding import generate_single_embedding
from app.services.vector_store import SearchResult, search

logger = logging.getLogger(__name__)

# ── System prompt ───────────────────────────────────────────

_SYSTEM_PROMPT: str = f"""You are PalmMind, an intelligent document assistant.
Your job is to answer user questions based ONLY on the provided context.
If the context does not contain the answer, say so honestly.
Always cite which parts of the context you used.

{BOOKING_SYSTEM_PROMPT}
"""


_hf_client: InferenceClient | None = None


def _get_hf_client(settings: Settings) -> InferenceClient:
    global _hf_client  # noqa: PLW0603
    if _hf_client is None:
        _hf_client = InferenceClient(
            api_key=settings.HF_API_TOKEN,
            provider=settings.HF_INFERENCE_PROVIDER,
        )
        logger.info(
            "HuggingFace InferenceClient initialised (provider=%s).",
            settings.HF_INFERENCE_PROVIDER,
        )
    return _hf_client


# ── Internal helpers ────────────────────────────────────────

def _build_context_block(results: list[SearchResult]) -> str:
    if not results:
        return "No relevant context found."

    lines: list[str] = []
    for idx, r in enumerate(results, start=1):
        lines.append(f"[{idx}] (score: {r.score:.3f}) {r.text}")
    return "\n\n".join(lines)


def _format_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in history
    ]


def _call_llm(
    settings: Settings,
    messages: list[dict[str, str]],
) -> str:
    client = _get_hf_client(settings)
    response = client.chat.completions.create(
        model=settings.CHAT_MODEL,
        messages=messages,
        max_tokens=1024,
        temperature=0.7,
    )
    return response.choices[0].message.content


def _reformulate_query(
    settings: Settings,
    history: list[dict[str, str]],
    current_query: str,
) -> str:
    if not history:
        return current_query

    reformulation_messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Given the conversation history and the latest user query, "
                "rewrite the query to be fully self-contained — it should "
                "make sense without the conversation history. "
                "Return ONLY the rewritten query, nothing else."
            ),
        },
    ]
    # Include recent history for context
    reformulation_messages.extend(history[-6:])
    reformulation_messages.append({"role": "user", "content": current_query})

    try:
        reformulated = _call_llm(settings, reformulation_messages)
        logger.info("Query reformulated: '%s' → '%s'", current_query, reformulated)
        return reformulated.strip()
    except Exception:
        logger.warning("Query reformulation failed, using original query.", exc_info=True)
        return current_query

async def run_rag_pipeline(
    session_id: str,
    query: str,
    settings: Settings,
    redis_client: aioredis.Redis,
    db: AsyncSession,
    top_k: int = 5,
) -> ChatResponse:
    
    history = await chat_memory.get_history(redis_client, session_id)

    reformulated_query = _reformulate_query(settings, history, query)

    query_embedding = generate_single_embedding(reformulated_query)

    search_results: list[SearchResult] = search(
        query_embedding=query_embedding,
        top_k=top_k,
    )

    context_block = _build_context_block(search_results)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
    ]

    messages.extend(_format_history(history[-10:]))

    user_message = (
        f"--- Retrieved Context ---\n{context_block}\n\n"
        f"--- User Question ---\n{query}"
    )
    messages.append({"role": "user", "content": user_message})

    raw_response = _call_llm(settings, messages)

    booking_info: BookingInfo | None = parse_booking_from_response(raw_response)
    booking_response = None

    if booking_info is not None:
        booking_response = await process_booking(booking_info, session_id, db)
        answer_text = strip_booking_block(raw_response)
        if not answer_text:
            answer_text = booking_response.message
    else:
        answer_text = raw_response

    sources = [
        SourceChunk(
            text=r.text[:300],
            score=r.score,
            document_id=r.document_id,
        )
        for r in search_results
    ]

    await chat_memory.add_message(redis_client, session_id, "user", query)
    await chat_memory.add_message(redis_client, session_id, "assistant", answer_text)

    return ChatResponse(
        session_id=session_id,
        answer=answer_text,
        sources=sources,
        booking=booking_info,
    )
