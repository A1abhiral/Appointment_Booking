import logging
import fitz  

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF: {exc}") from exc

    pages: list[str] = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            pages.append(text)
        logger.debug("Page %d: extracted %d characters", page_num, len(text))

    doc.close()

    full_text = "\n\n".join(pages)
    if not full_text.strip():
        raise ValueError("PDF contains no extractable text.")

    logger.info("Extracted %d characters from PDF (%d pages)", len(full_text), len(pages))
    return full_text


def extract_text_from_txt(file_bytes: bytes) -> str:

    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Failed to decode TXT file as UTF-8: {exc}") from exc

    if not text.strip():
        raise ValueError("TXT file is empty.")

    logger.info("Extracted %d characters from TXT file", len(text))
    return text


def extract_text(file_bytes: bytes, file_type: str) -> str:
   
    extractors = {
        "pdf": extract_text_from_pdf,
        "txt": extract_text_from_txt,
    }

    extractor = extractors.get(file_type)
    if extractor is None:
        raise ValueError(f"Unsupported file type: '{file_type}'. Supported: {list(extractors)}")

    return extractor(file_bytes)
