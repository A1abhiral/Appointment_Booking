import json
import logging
import re

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.booking import Booking
from app.schemas.booking import BookingInfo, BookingResponse

logger = logging.getLogger(__name__)

# ── System prompt fragment injected into the RAG prompt ─────
BOOKING_SYSTEM_PROMPT: str = """
You are also capable of booking interviews. When the user wants to book an
interview and provides (or you have already collected across the conversation)
ALL of the following details:
  - name (candidate full name)
  - email (valid email address)
  - date (in YYYY-MM-DD format)
  - time (in HH:MM 24-hour format)

Output a JSON block wrapped in ```booking markers like this:

```booking
{"name": "...", "email": "...", "date": "YYYY-MM-DD", "time": "HH:MM"}
```

If some details are missing, ask the user for the missing fields. Do NOT
output the booking JSON block until you have ALL four fields.
""".strip()


# Regex to extract the booking JSON block from LLM output 
_BOOKING_RE = re.compile(
    r"```booking\s*\n?\s*(\{.*?\})\s*\n?\s*```",
    re.DOTALL,
)


def parse_booking_from_response(response_text: str) -> BookingInfo | None:
    match = _BOOKING_RE.search(response_text)
    if not match:
        return None

    raw_json = match.group(1)
    try:
        data = json.loads(raw_json)
        booking = BookingInfo(**data)
        logger.info("Parsed booking from LLM response: %s", booking)
        return booking
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse booking JSON: %s — raw: %s", exc, raw_json)
        return None


def strip_booking_block(response_text: str) -> str:
    return _BOOKING_RE.sub("", response_text).strip()


async def process_booking(
    booking_info: BookingInfo,
    session_id: str,
    db: AsyncSession,
) -> BookingResponse:
    record = Booking(
        name=booking_info.name,
        email=booking_info.email,
        date=booking_info.date,
        time=booking_info.time,
        session_id=session_id,
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)

    logger.info("Booking #%d stored for session %s", record.id, session_id)

    return BookingResponse(
        booking_id=record.id,
        name=record.name,
        email=record.email,
        date=record.date,
        time=record.time,
        message=(
            f"Interview booked successfully for {record.name} "
            f"on {record.date} at {record.time}."
        ),
    )
