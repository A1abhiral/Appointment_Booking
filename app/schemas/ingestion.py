from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ChunkStrategy = Literal["recursive", "semantic"]


class IngestionResponse(BaseModel):
    document_id: int = Field(..., description="ID of the stored document record")
    filename: str = Field(..., description="Original filename")
    file_type: str = Field(..., description="File extension (pdf or txt)")
    chunk_strategy: ChunkStrategy = Field(..., description="Chunking strategy used")
    chunk_count: int = Field(..., ge=0, description="Number of chunks generated")
    total_characters: int = Field(..., ge=0, description="Total text length")
    uploaded_at: datetime = Field(..., description="Upload timestamp (UTC)")
