from pydantic import BaseModel, Field

from app.schemas.booking import BookingInfo


class ChatRequest(BaseModel):
    """Incoming chat request with session tracking."""

    session_id: str = Field(
        ...,
        min_length=1,
        description="Unique session identifier for conversation continuity",
    )
    query: str = Field(
        ...,
        min_length=1,
        description="User's natural-language question or instruction",
    )


class SourceChunk(BaseModel):
    """A single retrieved context chunk returned as a source reference."""

    text: str = Field(..., description="Content of the retrieved chunk")
    score: float = Field(..., description="Similarity score (0-1)")
    document_id: int | None = Field(None, description="Source document ID")


class ChatResponse(BaseModel):
    """Response from the conversational RAG pipeline."""

    session_id: str = Field(..., description="Echo of the session ID")
    answer: str = Field(..., description="LLM-generated answer")
    booking: BookingInfo | None = Field(
        None,
        description="Populated if the LLM detected and processed a booking request",
    )
