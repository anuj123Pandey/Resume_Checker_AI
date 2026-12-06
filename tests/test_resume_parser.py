"""Pytest suite for resume_parser.py."""

from __future__ import annotations

import pytest

from resume_parser import ParsedResume, ResumeParsingError, extract_text_from_pdf


def test_extract_text_single_page_pdf(make_pdf_bytes) -> None:
    """Verify valid single-page PDF extraction returns text and accurate counts."""
    pdf_bytes = make_pdf_bytes(
        ["Jane Doe\n\n\n\nSenior Python Engineer\n   SQL, FastAPI, Streamlit   "]
    )

    parsed = extract_text_from_pdf(pdf_bytes)

    assert isinstance(parsed, ParsedResume)
    assert parsed.page_count == 1
    assert "Jane Doe" in parsed.text
    assert "Senior Python Engineer" in parsed.text
    assert "\n\n\n" not in parsed.text
    assert parsed.word_count == len(parsed.text.split())
    assert parsed.char_count == len(parsed.text)


def test_extract_text_multipage_pdf(make_pdf_bytes) -> None:
    """Verify multi-page PDFs extract text across all pages in order."""
    pdf_bytes = make_pdf_bytes(
        [
            "Page 1: Summary and Python Skills",
            "Page 2: Backend Engineering Projects",
        ]
    )

    parsed = extract_text_from_pdf(pdf_bytes)

    assert parsed.page_count == 2
    assert "Page 1: Summary and Python Skills" in parsed.text
    assert "Page 2: Backend Engineering Projects" in parsed.text
    assert parsed.text.index("Page 1") < parsed.text.index("Page 2")


def test_extract_text_empty_bytes_raises() -> None:
    """Empty byte input should raise ResumeParsingError."""
    with pytest.raises(ResumeParsingError, match="empty"):
        extract_text_from_pdf(b"")


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"not a pdf at all",
        b"%PDF-1.4\n%corrupted truncated content",
        b"\x00\x01\x02\x03\x04",
    ],
)
def test_extract_text_corrupted_or_invalid_pdf_raises(bad_bytes: bytes) -> None:
    """Invalid or corrupted PDF bytes should raise ResumeParsingError."""
    with pytest.raises(ResumeParsingError, match="valid PDF"):
        extract_text_from_pdf(bad_bytes)


def test_extract_text_scanned_or_blank_pdf_raises(make_pdf_bytes) -> None:
    """A PDF containing only graphics/no selectable text should raise ResumeParsingError."""
    pdf_bytes = make_pdf_bytes([""], draw_rect_only=True)

    with pytest.raises(ResumeParsingError, match="No extractable text"):
        extract_text_from_pdf(pdf_bytes)


def test_extract_text_password_protected_pdf_raises(make_pdf_bytes) -> None:
    """Password-protected PDFs should raise a clear ResumeParsingError."""
    pdf_bytes = make_pdf_bytes(["Secret Resume Content"], password="topsecret")

    with pytest.raises(ResumeParsingError, match="password-protected"):
        extract_text_from_pdf(pdf_bytes)
