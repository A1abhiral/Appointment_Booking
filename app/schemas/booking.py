from pydantic import BaseModel, EmailStr, Field


class BookingInfo(BaseModel):
    """Structured booking information extracted by the LLM."""

    name: str = Field(..., min_length=1, description="Candidate's full name")
    email: EmailStr = Field(..., min_length=1, description="Candidate's email address")
    date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Interview date in YYYY-MM-DD format",
    )
    time: str = Field(
        ...,
        pattern=r"^\d{2}:\d{2}$",
        description="Interview time in HH:MM format",
    )


class BookingResponse(BaseModel):
    """Confirmation response after a booking is stored."""

    booking_id: int = Field(..., description="ID of the created booking record")
    name: str
    email: str
    date: str
    time: str
    message: str = Field(
        default="Interview booked successfully.",
        description="Human-readable confirmation message",
    )
