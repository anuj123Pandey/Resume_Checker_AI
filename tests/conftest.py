"""Shared pytest fixtures and helpers for Resume_Checker QA tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from google.genai import errors as genai_errors
import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def make_pdf_bytes():
    """Factory fixture to build valid, blank, or encrypted PDF bytes in memory."""

    def _factory(
        pages: list[str] | None = None,
        *,
        password: str | None = None,
        draw_rect_only: bool = False,
    ) -> bytes:
        doc = pymupdf.open()
        page_texts = pages if pages is not None else ["Sample resume text"]

        for text in page_texts:
            page = doc.new_page()
            if draw_rect_only:
                page.draw_rect(pymupdf.Rect(50, 50, 200, 200))
            elif text:
                page.insert_text((72, 72), text)

        if password is not None:
            pdf_bytes = doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=f"{password}_owner",
            )
        else:
            pdf_bytes = doc.tobytes()

        doc.close()
        return pdf_bytes

    return _factory


@pytest.fixture
def sample_analysis_payload() -> dict[str, Any]:
    """Return a valid structured payload matching GeminiAnalysisResult."""
    return {
        "match_score": 84.8,
        "technical_skills_score": 85,
        "experience_score": 80,
        "projects_score": 90,
        "education_score": 90,
        "keywords_score": 80,
        "matched_skills": ["Python", "FastAPI", "SQL"],
        "missing_skills": ["Docker", "Kubernetes"],
        "relevant_experience": [
            "Backend Developer role implementing Python FastAPI endpoints and SQL queries."
        ],
        "project_analysis": [
            "Built an invoice processing API with FastAPI and PostgreSQL demonstrating REST API design."
        ],
        "strengths": ["Clear backend Python and FastAPI experience."],
        "weaknesses": ["No containerization experience listed."],
        "recommendations": [
            "Highlight measurable latency or throughput gains on the FastAPI project."
        ],
        "summary": "Strong Python/FastAPI backend alignment with minor containerization gaps.",
        "score_explanations": {
            "technical_skills": "Resume demonstrates Python, FastAPI, and SQL required by JD; missing Docker/Kubernetes.",
            "experience": "Relevant backend API development responsibilities match role scope.",
            "projects": "Invoice processing FastAPI + PostgreSQL project proves practical implementation.",
            "education": "Computer Science background meets educational requirements.",
            "keywords": "Key backend responsibilities and database terms appear in context.",
        },
        "relevant_skills_found": ["Python", "SQL", "FastAPI"],
        "interview_questions": [
            "How did you structure validation and error handling in your FastAPI API?",
            "What PostgreSQL indexing or query optimizations did you use?",
            "How would you containerize your FastAPI service using Docker?",
            "How did you test your invoice processing endpoints?",
            "What bottlenecks did you encounter in Python backend development?",
        ],
    }


@pytest.fixture
def sample_analysis_json(sample_analysis_payload: dict[str, Any]) -> str:
    """Return serialized JSON for sample_analysis_payload."""
    return json.dumps(sample_analysis_payload)


@pytest.fixture
def make_api_error():
    """Factory fixture for creating google.genai.errors.APIError instances."""

    def _factory(code: int, message: str = "API error", status: str | None = None) -> genai_errors.APIError:
        resolved_status = status or ("UNAVAILABLE" if code == 503 else "ERROR")
        return genai_errors.APIError(
            code,
            {"error": {"code": code, "message": message, "status": resolved_status}},
        )

    return _factory
