import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.dependencies import get_db_session
from app.models.document import Document
from app.schemas.ingestion import ChunkStrategy, IngestionResponse
from app.services.chunking import chunk_text
from app.services.document_processor import extract_text
from app.services.embedding import generate_embeddings
from app.services.vector_store import upsert_chunks

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])

_ALLOWED_TYPES: set[str] = {"pdf", "txt"}


@router.post(
    "",
    response_model=IngestionResponse,
    status_code=201,
    summary="Ingest a PDF or TXT document"
)
async def ingest_document(
    file: Annotated[UploadFile, File(description="PDF or TXT file to ingest")],
    chunk_strategy: Annotated[
        ChunkStrategy,
        Form(description="Chunking strategy: 'recursive' or 'semantic'"),
    ] = "semantic",
    db: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> IngestionResponse:
    """Handle document upload, processing, and storage pipeline."""

    # Validate file type 
    filename = file.filename or "unknown"
    extension = filename.rsplit(".", maxsplit=1)[-1].lower() if "." in filename else ""

    if extension not in _ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{extension}'. Allowed: {_ALLOWED_TYPES}",
        )

    # Read file bytes 
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Extract text 
    try:
        text = extract_text(file_bytes, extension)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Chunk text 
    try:
        chunks = chunk_text(
            text,
            strategy=chunk_strategy,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            embeddings_fn=generate_embeddings if chunk_strategy == "semantic" else None,
            threshold_percentile=settings.SEMANTIC_THRESHOLD_PERCENTILE,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No text chunks produced.")

    # Save document metadata to DB (need ID for vector metadata) 
    doc = Document(
        filename=filename,
        file_type=extension,
        chunk_strategy=chunk_strategy,
        chunk_count=len(chunks),
        total_characters=len(text),
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    # Generate embeddings 
    try:
        embeddings = generate_embeddings(chunks)
    except Exception as exc:
        logger.error("Embedding generation failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Embedding generation failed: {exc}",
        ) from exc

    # Store in Pinecone 
    try:
        upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            document_id=doc.id,
            filename=filename,
        )
    except Exception as exc:
        logger.error("Pinecone upsert failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Vector store upsert failed: {exc}",
        ) from exc

    logger.info(
        "Ingested '%s': %d chunks (%s strategy), doc_id=%d",
        filename,
        len(chunks),
        chunk_strategy,
        doc.id,
    )

    return IngestionResponse(
        document_id=doc.id,
        filename=filename,
        file_type=extension,
        chunk_strategy=chunk_strategy,
        chunk_count=len(chunks),
        total_characters=len(text),
        uploaded_at=doc.uploaded_at,
    )
