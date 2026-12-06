"""Pytest suite for job_matcher.py (keyword matching, Gemini integration, retries, validation, security)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import job_matcher


# ---------------------------------------------------------------------------
# Baseline keyword matching & empty-input tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("resume_text", "jd_text"),
    [
        ("", "Python Developer with SQL"),
        ("   \n\t ", "Python Developer with SQL"),
        ("Python Developer with SQL", ""),
        ("Python Developer with SQL", "   \n "),
    ],
)
def test_keyword_match_empty_inputs_raise(resume_text: str, jd_text: str) -> None:
    """Empty or whitespace-only inputs should raise JobMatchError."""
    with pytest.raises(job_matcher.JobMatchError):
        job_matcher.analyze_resume_against_job(resume_text, jd_text)


def test_keyword_match_jd_only_stop_words_raises() -> None:
    """A job description with no meaningful keywords should raise JobMatchError."""
    with pytest.raises(job_matcher.JobMatchError, match="meaningful keywords"):
        job_matcher.analyze_resume_against_job(
            "Python FastAPI developer",
            "Looking for strong team candidate with years experience and skills",
        )


def test_keyword_match_calculations_and_tech_tokens() -> None:
    """Verify keyword score calculation, deduplication, and technical tokens."""
    resume = "Built APIs in Python, C, R, .NET, C++, C#, Node.js, and CI/CD pipelines."
    jd = "Need Python, Python, C, R, .NET, C++, C#, Node.js, CI/CD, Docker, Kubernetes."

    result = job_matcher.analyze_resume_against_job(resume, jd)

    assert result.total_jd_keywords == 10
    assert result.matched_keywords == [
        "python",
        "c",
        "r",
        ".net",
        "c++",
        "c#",
        "node.js",
        "ci/cd",
    ]
    assert result.missing_keywords == ["docker", "kubernetes"]
    assert result.keyword_match_score == round((8 / 10) * 100, 1)
    assert result.resume_word_count == len(resume.split())
    assert result.jd_word_count == len(jd.split())


def test_keyword_tokenizer_ignores_numeric_and_apostrophe_noise() -> None:
    """Numeric tokens (5+, 3.5) and apostrophe fragments (company's -> s) are not skills."""
    jd = "Need 5+ years Python, 3.5 years R, 3.5+ years .NET 8, and company's CI/CD."
    resume = "Python, R, .NET, CI/CD."

    result = job_matcher.analyze_resume_against_job(resume, jd)

    assert result.matched_keywords == ["python", "r", ".net", "ci/cd"]
    assert result.missing_keywords == []
    assert result.keyword_match_score == 100.0
    for noise in ("5+", "3.5", "3.5+", "8", "s"):
        assert noise not in result.matched_keywords
        assert noise not in result.missing_keywords


def test_keyword_match_full_and_zero_scores_and_preview_limit() -> None:
    """Verify 100%, 0%, and max_missing_preview truncation."""
    full = job_matcher.analyze_resume_against_job("Python SQL", "Python SQL")
    assert full.keyword_match_score == 100.0
    assert full.missing_keywords == []

    zero = job_matcher.analyze_resume_against_job("Java Spring", "Python SQL Docker")
    assert zero.keyword_match_score == 0.0
    assert zero.matched_keywords == []
    assert zero.missing_keywords == ["python", "sql", "docker"]

    truncated = job_matcher.analyze_resume_against_job(
        "Java", "Python SQL Docker Kubernetes Redis", max_missing_preview=2
    )
    assert len(truncated.missing_keywords) == 2


# ---------------------------------------------------------------------------
# Gemini empty-input, config, and API-key privacy tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("resume_text", "jd_text"),
    [
        ("", "Python role"),
        ("   ", "Python role"),
        ("Python developer", ""),
        ("Python developer", "   "),
    ],
)
def test_gemini_empty_inputs_raise(resume_text: str, jd_text: str) -> None:
    """analyze_resume_with_gemini must reject empty resume or job description."""
    with pytest.raises(job_matcher.JobMatchError):
        job_matcher.analyze_resume_with_gemini(resume_text, jd_text)


@pytest.mark.parametrize("bad_key", ["", "   ", "your_gemini_api_key_here"])
def test_missing_or_placeholder_api_key_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_key: str
) -> None:
    """Missing, blank, or placeholder API keys must raise GeminiConfigError."""
    env_file = tmp_path / ".env"
    env_file.write_text(f"GEMINI_API_KEY={bad_key}\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(job_matcher.GeminiConfigError, match="GEMINI_API_KEY"):
        job_matcher._load_api_key(env_path=env_file, api_key=bad_key)


def test_os_env_api_key_takes_precedence_over_secrets_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing OS/container GEMINI_API_KEY must win over provided secrets and .env."""
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dotenv_file_key\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "os_container_key")

    loaded = job_matcher._load_api_key(env_path=env_file, api_key="streamlit_secret_key")
    assert loaded == "os_container_key"


def test_provided_secret_key_takes_precedence_over_dotenv_when_os_env_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provided secret (e.g. st.secrets) must be used before .env when OS env is unset."""
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dotenv_file_key\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    loaded = job_matcher._load_api_key(env_path=env_file, api_key="streamlit_secret_key")
    assert loaded == "streamlit_secret_key"


def test_dotenv_used_when_os_env_and_secret_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local .env GEMINI_API_KEY should load when both OS env and secrets are absent."""
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=dotenv_only_key\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    loaded = job_matcher._load_api_key(env_path=env_file, api_key=None)
    assert loaded == "dotenv_only_key"


def test_api_key_never_exposed_in_errors_or_output(
    capsys: pytest.CaptureFixture[str],
    make_api_error,
) -> None:
    """API keys must never leak in error messages, status callbacks, or stdout/stderr."""
    secret_key = "AIzaSySecretTestKey1234567890"
    statuses: list[str] = []
    client = MagicMock()
    client.models.generate_content.side_effect = make_api_error(
        401, f"Unauthorized request using key {secret_key}"
    )

    with patch.object(job_matcher, "_load_api_key", return_value=secret_key), \
         patch.object(job_matcher.genai, "Client", return_value=client):
        with pytest.raises(job_matcher.GeminiAPIError) as exc_info:
            job_matcher.analyze_resume_with_gemini(
                "Python developer", "Need Python", status_callback=statuses.append
            )

    captured = capsys.readouterr()
    assert secret_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert all(secret_key not in msg for msg in statuses)
    assert secret_key not in captured.out
    assert secret_key not in captured.err


# ---------------------------------------------------------------------------
# Gemini success, non-retryable failure, retry & fallback tests
# ---------------------------------------------------------------------------


def test_gemini_success_with_primary_model(sample_analysis_json: str) -> None:
    """Verify mocked Gemini call uses primary model and returns validated schema."""
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(text=sample_analysis_json)

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client) as mock_client_cls:
        result = job_matcher.analyze_resume_with_gemini(
            "Python FastAPI developer", "Seeking Python FastAPI engineer"
        )

    mock_client_cls.assert_called_once_with(api_key="fake-key")
    assert client.models.generate_content.call_count == 1
    call_kwargs = client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert job_matcher.GEMINI_TIMEOUT_MS == 12_000
    assert call_kwargs["config"].http_options.timeout == 12_000
    assert call_kwargs["config"].max_output_tokens == 1200
    assert result.model_used == "gemini-3.5-flash-lite"
    assert len(result.interview_questions) == 5
    assert result.matching_skills == ["Python", "FastAPI"]


def test_gemini_timeout_retries_bounded_and_recovers(
    sample_analysis_json: str,
) -> None:
    """TimeoutError should retry up to MAX_RETRIES with backoff and recover if resolved."""
    sleeps: list[float] = []
    statuses: list[str] = []
    client = MagicMock()
    client.models.generate_content.side_effect = [
        TimeoutError("Request timed out"),
        SimpleNamespace(text=sample_analysis_json),
    ]

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        result = job_matcher.analyze_resume_with_gemini(
            "Python dev", "Need Python", status_callback=statuses.append
        )

    assert result.model_used == "gemini-3.5-flash-lite"
    assert sleeps == [0.5]
    assert client.models.generate_content.call_count == 2
    assert any("timed out" in msg.lower() for msg in statuses)
    assert any("attempt 2/2" in msg.lower() for msg in statuses)


def test_gemini_timeout_exhausted_triggers_fallback_and_recovers(
    sample_analysis_json: str,
) -> None:
    """Exhausted primary timeouts should verify and switch to gemini-3.1-flash-lite."""
    sleeps: list[float] = []
    statuses: list[str] = []
    client = MagicMock()
    client.models.get.return_value = SimpleNamespace(
        name="models/gemini-3.1-flash-lite",
        supported_actions=["generateContent"],
    )
    client.models.generate_content.side_effect = [
        TimeoutError("Read timed out"),
        TimeoutError("Read timed out"),
        SimpleNamespace(text=sample_analysis_json),
    ]

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        result = job_matcher.analyze_resume_with_gemini(
            "Python dev", "Need Python", status_callback=statuses.append
        )

    assert result.model_used == "gemini-3.1-flash-lite"
    assert sleeps == [0.5]
    client.models.get.assert_called_once_with(model="gemini-3.1-flash-lite")
    models_called = [c.kwargs["model"] for c in client.models.generate_content.call_args_list]
    assert models_called == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert client.models.generate_content.call_args_list[-1].kwargs["config"].http_options.timeout == 12_000
    assert any("Switching to fallback model" in msg for msg in statuses)


def test_gemini_timeout_both_models_fail_bounded() -> None:
    """Repeated timeouts on both primary and fallback remain strictly bounded."""
    sleeps: list[float] = []
    client = MagicMock()
    client.models.get.return_value = SimpleNamespace(
        name="models/gemini-3.1-flash-lite",
        supported_actions=["generateContent"],
    )
    client.models.generate_content.side_effect = TimeoutError("Read timed out")

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        with pytest.raises(job_matcher.GeminiAPIError, match="Both primary model"):
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")

    assert sleeps == [0.5, 0.5]
    assert client.models.generate_content.call_count == 4


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_gemini_non_retryable_4xx_error_fails_without_retry_or_fallback(
    status_code: int, make_api_error
) -> None:
    """Permanent 4xx errors must fail immediately without retries or fallback."""
    client = MagicMock()
    client.models.generate_content.side_effect = make_api_error(status_code, "Client error")

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep") as mock_sleep:
        with pytest.raises(job_matcher.GeminiAPIError) as exc_info:
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")

    assert exc_info.value.status_code == status_code
    assert client.models.generate_content.call_count == 1
    client.models.get.assert_not_called()
    mock_sleep.assert_not_called()


def test_gemini_429_rate_limit_handled_separately_without_retry_or_fallback(
    make_api_error,
) -> None:
    """429 quota/rate-limit errors must raise GeminiRateLimitError without retrying or falling back."""
    client = MagicMock()
    client.models.generate_content.side_effect = make_api_error(
        429, "Quota exceeded for requests per minute"
    )

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep") as mock_sleep:
        with pytest.raises(job_matcher.GeminiRateLimitError, match="429") as exc_info:
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")

    assert exc_info.value.status_code == 429
    assert client.models.generate_content.call_count == 1
    client.models.get.assert_not_called()
    mock_sleep.assert_not_called()


def test_gemini_503_retries_once_and_recovers_with_backoff(
    sample_analysis_json: str, make_api_error
) -> None:
    """Primary model should retry once (0.5s) with fast status updates and recover."""
    statuses: list[str] = []
    sleeps: list[float] = []
    client = MagicMock()
    client.models.generate_content.side_effect = [
        make_api_error(503, "High demand"),
        SimpleNamespace(text=sample_analysis_json),
    ]

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        result = job_matcher.analyze_resume_with_gemini(
            "Python dev", "Need Python", status_callback=statuses.append
        )

    assert result.model_used == "gemini-3.5-flash-lite"
    assert sleeps == [0.5]
    assert client.models.generate_content.call_count == 2
    assert any("attempt 1/2" in msg.lower() for msg in statuses)
    assert any("retry 1/1" in msg for msg in statuses)
    assert any("attempt 2/2" in msg.lower() for msg in statuses)


def test_generate_with_retries_exponential_backoff(make_api_error, sample_analysis_json) -> None:
    """_generate_with_retries scales wait times exponentially when max_retries > 1."""
    sleeps: list[float] = []
    client = MagicMock()
    client.models.generate_content.side_effect = [
        make_api_error(503, "High demand"),
        make_api_error(503, "High demand"),
        SimpleNamespace(text=sample_analysis_json),
    ]

    with patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        resp = job_matcher._generate_with_retries(
            client=client,
            model="gemini-3.5-flash-lite",
            contents="prompt",
            config=MagicMock(),
            api_key="fake-key",
            max_retries=2,
            base_delay=1.0,
        )

    assert resp.text == sample_analysis_json
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize("status_code", [500, 502, 503, 504])
def test_gemini_transient_errors_fall_back_to_primary_backup(
    status_code: int, sample_analysis_json: str, make_api_error
) -> None:
    """Exhausted 500/502/503/504 errors on primary should verify and switch to fallback."""
    statuses: list[str] = []
    sleeps: list[float] = []
    client = MagicMock()
    client.models.get.return_value = SimpleNamespace(
        name="models/gemini-3.1-flash-lite",
        supported_actions=["generateContent"],
    )
    client.models.generate_content.side_effect = [
        make_api_error(status_code, "Transient server error"),
        make_api_error(status_code, "Transient server error"),
        SimpleNamespace(text=sample_analysis_json),
    ]

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        result = job_matcher.analyze_resume_with_gemini(
            "Python dev", "Need Python", status_callback=statuses.append
        )

    assert result.model_used == "gemini-3.1-flash-lite"
    assert sleeps == [0.5]
    client.models.get.assert_called_once_with(model="gemini-3.1-flash-lite")
    models_called = [c.kwargs["model"] for c in client.models.generate_content.call_args_list]
    assert models_called == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert client.models.generate_content.call_args_list[-1].kwargs["config"].http_options.timeout == 12_000
    assert any("gemini-3.1-flash-lite" in msg for msg in statuses)


def test_gemini_504_both_models_fail_bounded(make_api_error) -> None:
    """When both primary and fallback fail with 504, retries stay bounded at MAX_RETRIES."""
    sleeps: list[float] = []
    client = MagicMock()
    client.models.get.return_value = SimpleNamespace(
        name="models/gemini-3.1-flash-lite",
        supported_actions=["generateContent"],
    )
    client.models.generate_content.side_effect = make_api_error(504, "Deadline exceeded")

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        with pytest.raises(job_matcher.GeminiAPIError, match="Both primary model") as exc_info:
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")

    assert exc_info.value.status_code == 504
    assert exc_info.value.is_timeout is True
    assert client.models.generate_content.call_count == 4
    assert sleeps == [0.5, 0.5]


def test_gemini_fallback_unavailable_raises_clear_error(make_api_error) -> None:
    """Unavailable fallback model must raise GeminiAPIError instead of crashing."""
    client = MagicMock()
    client.models.generate_content.side_effect = make_api_error(503, "High demand")
    client.models.get.side_effect = make_api_error(404, "Model not found")

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep"):
        with pytest.raises(job_matcher.GeminiAPIError, match="unavailable for your API key"):
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")


def test_gemini_fallback_missing_generate_content_action_rejected(make_api_error) -> None:
    """Fallback model lacking generateContent support should be rejected cleanly."""
    client = MagicMock()
    client.models.generate_content.side_effect = make_api_error(503, "High demand")
    client.models.get.return_value = SimpleNamespace(
        name="models/gemini-3.1-flash-lite",
        supported_actions=["embedContent"],
    )

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep"):
        with pytest.raises(job_matcher.GeminiAPIError, match="does not support generateContent"):
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")


def test_gemini_both_primary_and_fallback_fail_bounded(make_api_error) -> None:
    """When both primary and fallback fail with 503, retries stay strictly bounded."""
    sleeps: list[float] = []
    client = MagicMock()
    client.models.get.return_value = SimpleNamespace(
        name="models/gemini-3.1-flash-lite",
        supported_actions=["generateContent"],
    )
    client.models.generate_content.side_effect = make_api_error(503, "High demand")

    with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
         patch.object(job_matcher.genai, "Client", return_value=client), \
         patch.object(job_matcher.time, "sleep", side_effect=sleeps.append):
        with pytest.raises(job_matcher.GeminiAPIError, match="Both primary model"):
            job_matcher.analyze_resume_with_gemini("Python dev", "Need Python")

    assert client.models.generate_content.call_count == 4
    assert sleeps == [0.5, 0.5]


def test_compact_prompt_text_reduces_redundant_whitespace() -> None:
    """Prompt builder collapses repeated spaces and excess blank lines without losing content."""
    prompt = job_matcher._build_gemini_prompt(
        "Python     FastAPI\n\n\n\nDocker   AWS",
        "Need   Python\t\tSQL\n\n\n\nKubernetes",
    )
    assert "     " not in prompt
    assert "\n\n\n" not in prompt
    assert "Python FastAPI" in prompt
    assert "Need Python SQL" in prompt


# ---------------------------------------------------------------------------
# JSON parsing, Pydantic validation, and exact 5 interview questions tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_raw",
    [
        None,
        "",
        "   \n ",
        "{invalid json",
        "[]",
        '"just a string"',
    ],
)
def test_invalid_json_responses_raise_validation_error(bad_raw: str | None) -> None:
    """Empty, malformed, or non-object JSON responses must raise GeminiValidationError."""
    with pytest.raises(job_matcher.GeminiValidationError):
        job_matcher._parse_and_validate_response(bad_raw)


def test_markdown_fenced_valid_json_parses(sample_analysis_json: str) -> None:
    """Markdown ```json fences around valid JSON should still parse and validate."""
    fenced = f"```json\n{sample_analysis_json}\n```"
    parsed = job_matcher._parse_and_validate_response(fenced)
    assert len(parsed.interview_questions) == 5


def test_missing_required_schema_field_raises(sample_analysis_payload: dict) -> None:
    """Missing any required analysis field should fail Pydantic validation."""
    del sample_analysis_payload["resume_strengths"]
    with pytest.raises(job_matcher.GeminiValidationError, match="schema validation"):
        job_matcher._parse_and_validate_response(json.dumps(sample_analysis_payload))


@pytest.mark.parametrize(
    "questions",
    [
        [],
        ["Q1?", "Q2?", "Q3?", "Q4?"],
        ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?", "Q6?"],
        ["Q1?", "Q2?", "Q3?", "Q4?", "   "],
    ],
)
def test_interview_questions_must_be_exactly_five(
    sample_analysis_payload: dict, questions: list[str]
) -> None:
    """Responses without exactly 5 non-empty interview questions must fail validation."""
    sample_analysis_payload["interview_questions"] = questions
    with pytest.raises(job_matcher.GeminiValidationError, match="schema validation"):
        job_matcher._parse_and_validate_response(json.dumps(sample_analysis_payload))


def test_non_string_list_entries_fail_validation(sample_analysis_payload: dict) -> None:
    """Non-string elements inside analysis lists must fail validation."""
    sample_analysis_payload["matching_skills"] = ["Python", 123]
    with pytest.raises(job_matcher.GeminiValidationError, match="schema validation"):
        job_matcher._parse_and_validate_response(json.dumps(sample_analysis_payload))
