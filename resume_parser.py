"""PDF resume parsing utilities built on PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
import re

import pymupdf


class ResumeParsingError(Exception):
    """Raised when a resume PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class ParsedResume:
    """Structured output from extracting text out of a PDF resume."""

    text: str
    page_count: int
    word_count: int
    char_count: int


def _normalize_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving paragraph breaks."""
    lines = [line.strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to 2 for readability
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_pdf(file_bytes: bytes) -> ParsedResume:
    """Extract and normalize text from an uploaded PDF file's bytes.

    Args:
        file_bytes: Raw bytes of the uploaded PDF document.

    Returns:
        ParsedResume containing the extracted text and basic statistics.

    Raises:
        ResumeParsingError: If the file is empty, invalid, encrypted,
            or contains no extractable text (for example, a scanned image PDF).
    """
    if not file_bytes:
        raise ResumeParsingError("The uploaded file is empty.")

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ResumeParsingError(
            "Unable to open the file as a valid PDF. Please check that the file is not corrupted."
        ) from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ResumeParsingError(
                "This PDF is password-protected. Please upload an unlocked PDF."
            )

        page_count = doc.page_count
        if page_count == 0:
            raise ResumeParsingError("The uploaded PDF has no pages.")

        page_texts: list[str] = []
        for page_index in range(page_count):
            page = doc.load_page(page_index)
            text = page.get_text("text")
            if text and text.strip():
                page_texts.append(text)
    except ResumeParsingError:
        raise
    except Exception as exc:
        raise ResumeParsingError(
            "An error occurred while reading pages from the PDF."
        ) from exc
    finally:
        doc.close()

    combined_text = _normalize_text("\n\n".join(page_texts))
    if not combined_text:
        raise ResumeParsingError(
            "No extractable text was found in this PDF. "
            "If it is a scanned or image-based PDF, please upload a text-based PDF."
        )

    words = combined_text.split()
    return ParsedResume(
        text=combined_text,
        page_count=page_count,
        word_count=len(words),
        char_count=len(combined_text),
    )
