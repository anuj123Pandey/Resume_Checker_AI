"""Unit tests for standalone ats_evaluator.py."""

from __future__ import annotations

import io

import pymupdf
import pytest

import ats_evaluator

CLEAN_RESUME_TEXT = """Jane Doe
San Francisco, CA | jane.doe@example.com | +1 (415) 555-0192 | https://github.com/janedoe

SUMMARY
Senior Backend Python Developer with 6 years building scalable APIs, distributed pipelines, and cloud infrastructure.

EXPERIENCE
Senior Backend Engineer | Acme Cloud | 2022 - Present
- Designed and scaled Python and FastAPI microservices handling 50M requests per day with low p99 latency.
- Optimized PostgreSQL indexing and Redis caching layers to reduce database CPU usage by 42 percent.
- Automated Docker image builds and Kubernetes deployments across AWS clusters using GitHub Actions.

Software Engineer | Beta Systems | 2019 - 2022
- Built asynchronous worker pipelines with Celery, RabbitMQ, and SQL for financial reporting workflows.
- Maintained comprehensive automated pytest suites achieving 92 percent code coverage across core APIs.

PROJECTS
AI Resume Screener
- Developed a Streamlit and PyMuPDF screening tool for keyword matching and structured evaluation.

TECHNICAL SKILLS
Python, FastAPI, Django, PostgreSQL, Redis, Docker, Kubernetes, AWS, Git, Pytest

EDUCATION
B.S. in Computer Science, State University, 2019
"""


def _build_pdf_from_text(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 50), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _make_png_pixmap_bytes(width: int, height: int) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, (37, 99, 235))
    return pix.tobytes("png")


def test_clean_single_column_resume_scores_ats_friendly(caplog, capsys) -> None:
    """Well-structured single-column resume should score ATS Friendly with no leaks in logs."""
    pdf_bytes = _build_pdf_from_text([CLEAN_RESUME_TEXT])
    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)

    assert isinstance(result, ats_evaluator.ATSEvaluationResult)
    assert result.ats_score == 100.0
    assert result.status_label == "ATS Friendly"
    assert len(result.checks) == 5
    assert all(chk.status == "pass" for chk in result.checks)
    assert result.warnings == []
    assert result.supported_checks
    assert result.unsupported_limitations

    # Confirm no resume PII / text was logged or printed
    captured = capsys.readouterr()
    assert "jane.doe@example.com" not in caplog.text
    assert "jane.doe@example.com" not in captured.out
    assert "415" not in caplog.text


def test_missing_contact_and_sections_produce_explainable_deductions() -> None:
    """Missing email/phone and missing core headings must deduct exact documented points."""
    sparse_resume = (
        "Jane Doe\n"
        "A dedicated engineer who worked on several systems and tools across multiple years.\n"
        "- Improved latency across internal dashboards and batch tools.\n"
        "- Collaborated with peers on testing and deployment checklists.\n"
        "- Documented onboarding guides for team members.\n"
    )
    pdf_bytes = _build_pdf_from_text([sparse_resume])
    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)

    contact_chk = next(c for c in result.checks if c.name == "Contact Information")
    section_chk = next(c for c in result.checks if c.name == "Standard Section Headings")

    assert contact_chk.score == 0
    assert "-7 pts" in contact_chk.details
    assert "-5 pts" in contact_chk.details
    assert section_chk.score == 0
    assert any("email" in w.lower() for w in result.warnings)
    assert result.status_label == "ATS Risk"
    assert result.ats_score < 60.0


def test_pdf_hyperlink_only_contact_is_detected() -> None:
    """Profile URLs stored as clickable PDF link annotations are still recognized."""
    doc = pymupdf.open()
    page = doc.new_page()
    text_no_literal_url = CLEAN_RESUME_TEXT.replace("https://github.com/janedoe", "GitHub")
    page.insert_text((50, 50), text_no_literal_url, fontsize=10)
    page.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(150, 50, 220, 68),
            "uri": "https://github.com/janedoe",
        }
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)
    contact_chk = next(c for c in result.checks if c.name == "Contact Information")
    assert contact_chk.score == ats_evaluator.MAX_CONTACT_SCORE


def test_multicolumn_layout_reported_as_potential_risk_not_automatic_failure() -> None:
    """Multi-column PDFs trigger a warn risk with documented deduction rather than failing outright."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    left_col = (
        "EXPERIENCE\n"
        "Senior Engineer at Acme\n"
        "- Built distributed APIs\n"
        "- Scaled Redis caches\n\n"
        "PROJECTS\n"
        "- Built resume checker tool\n"
        "- Automated CI/CD pipelines"
    )
    right_col = (
        "SKILLS\n"
        "Python, FastAPI, Docker\n"
        "PostgreSQL, Kubernetes, AWS\n\n"
        "EDUCATION\n"
        "B.S. Computer Science\n"
        "Graduated 2019"
    )
    page.insert_textbox(pymupdf.Rect(40, 120, 260, 420), left_col, fontsize=10)
    page.insert_textbox(pymupdf.Rect(330, 120, 560, 420), right_col, fontsize=10)
    page.insert_text((40, 60), "Jane Doe | jane@example.com | +1 555 123 4567 | https://linkedin.com/in/jdoe", fontsize=10)
    pdf_bytes = doc.tobytes()
    doc.close()

    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)
    layout_chk = next(c for c in result.checks if c.name == "Layout & Parsing Complexity")
    assert layout_chk.status == "warn"
    assert layout_chk.score == ats_evaluator.MAX_LAYOUT_SCORE - 6
    assert "-6 pts" in layout_chk.details
    assert any("multi-column" in w.lower() for w in result.warnings)


def test_small_decorative_image_not_penalized_when_text_is_selectable() -> None:
    """Small logos/icons on text-complete resumes must NOT incur an arbitrary image penalty."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 90), CLEAN_RESUME_TEXT, fontsize=10)
    # Small 36x36 decorative corner icon (~0.27% of page area)
    page.insert_image(pymupdf.Rect(520, 30, 556, 66), stream=_make_png_pixmap_bytes(36, 36))
    pdf_bytes = doc.tobytes()
    doc.close()

    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)
    layout_chk = next(c for c in result.checks if c.name == "Layout & Parsing Complexity")
    assert layout_chk.score == ats_evaluator.MAX_LAYOUT_SCORE
    assert layout_chk.status == "pass"
    assert "no deduction" in layout_chk.details.lower()


def test_dominant_image_with_sparse_text_is_flagged() -> None:
    """Large graphic covering significant page area with sparse selectable text flags image risk."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    # Only minimal selectable text + huge embedded graphic >25% of page
    page.insert_text((50, 50), "Jane Doe Resume\njane@example.com", fontsize=10)
    page.insert_image(pymupdf.Rect(50, 100, 550, 620), stream=_make_png_pixmap_bytes(500, 520))
    pdf_bytes = doc.tobytes()
    doc.close()

    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)
    layout_chk = next(c for c in result.checks if c.name == "Layout & Parsing Complexity")
    assert layout_chk.score <= ats_evaluator.MAX_LAYOUT_SCORE - 8
    assert "-8 pts" in layout_chk.details
    assert any("image" in w.lower() for w in result.warnings)


def test_table_grid_pdf_flags_table_deduction() -> None:
    """PDF containing an explicit drawn table grid should report a table warning & deduction."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 50), CLEAN_RESUME_TEXT, fontsize=10)
    # Draw a clean 2x2 bordered table grid in lower half
    x_cols = [60, 260, 500]
    y_rows = [520, 555, 590]
    shape = page.new_shape()
    for y in y_rows:
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        shape.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    page.insert_text((70, 540), "Skill", fontsize=9)
    page.insert_text((270, 540), "Level", fontsize=9)
    page.insert_text((70, 575), "Python", fontsize=9)
    page.insert_text((270, 575), "Expert", fontsize=9)
    pdf_bytes = doc.tobytes()
    doc.close()

    result = ats_evaluator.evaluate_resume_ats(pdf_bytes)
    layout_chk = next(c for c in result.checks if c.name == "Layout & Parsing Complexity")
    assert "-6 pts" in layout_chk.details
    assert any("table" in w.lower() for w in result.warnings)


def test_garbled_characters_reduce_readability_score() -> None:
    """Replacement glyphs (\ufffd) exceeding 1% threshold must explain readability deduction."""
    garbled = CLEAN_RESUME_TEXT + ("\ufffd" * 80)
    pdf_bytes = _build_pdf_from_text([garbled])
    result = ats_evaluator.evaluate_resume_ats(pdf_bytes, extracted_text=garbled)
    read_chk = next(c for c in result.checks if c.name == "PDF Readability & Text Extraction")
    assert read_chk.score < ats_evaluator.MAX_READABILITY_SCORE
    assert "unreadable" in read_chk.details.lower()


def test_invalid_empty_and_encrypted_pdfs_raise_ats_evaluation_error(make_pdf_bytes) -> None:
    """Empty, corrupted, blank-image, and encrypted PDFs raise ATSEvaluationError cleanly."""
    with pytest.raises(ats_evaluator.ATSEvaluationError):
        ats_evaluator.evaluate_resume_ats(b"")

    with pytest.raises(ats_evaluator.ATSEvaluationError):
        ats_evaluator.evaluate_resume_ats(b"not-a-pdf")

    encrypted = make_pdf_bytes([CLEAN_RESUME_TEXT], password="secret")
    with pytest.raises(ats_evaluator.ATSEvaluationError, match="Password-protected"):
        ats_evaluator.evaluate_resume_ats(encrypted)

    blank_graphic = make_pdf_bytes([""], draw_rect_only=True)
    with pytest.raises(ats_evaluator.ATSEvaluationError, match="No selectable text"):
        ats_evaluator.evaluate_resume_ats(blank_graphic)


def test_ats_evaluator_independent_of_job_matcher() -> None:
    """ats_evaluator module must remain independent of job_matcher and streamlit."""
    import sys

    assert "job_matcher" not in vars(ats_evaluator)
    assert "streamlit" not in vars(ats_evaluator)
    assert ats_evaluator.__file__ is not None
