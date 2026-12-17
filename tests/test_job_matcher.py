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
    assert call_kwargs["config"].max_output_tokens == 2048
    assert result.model_used == "gemini-3.5-flash-lite"
    assert len(result.interview_questions) == 5
    assert result.matching_skills == ["Python", "FastAPI", "SQL"]
    assert result.match_score == 84.8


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
    del sample_analysis_payload["strengths"]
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
    sample_analysis_payload["matched_skills"] = ["Python", 123]
    with pytest.raises(job_matcher.GeminiValidationError, match="schema validation"):
        job_matcher._parse_and_validate_response(json.dumps(sample_analysis_payload))


# ---------------------------------------------------------------------------
# Weighted scoring, skill normalization, and evaluation accuracy tests
# ---------------------------------------------------------------------------


def test_weighted_match_score_formula_and_configurable_weights() -> None:
    """Weighted score formula must follow 35/25/20/10/10 and support custom weights."""
    default_score = job_matcher.calculate_weighted_match_score(
        technical_skills_score=80,
        experience_score=60,
        projects_score=90,
        education_score=100,
        keywords_score=70,
    )
    # 0.35*80 + 0.25*60 + 0.20*90 + 0.10*100 + 0.10*70 = 28 + 15 + 18 + 10 + 7 = 78.0
    assert default_score == 78.0

    custom = job_matcher.ScoringWeights(
        technical_skills=0.50,
        experience=0.20,
        projects=0.15,
        education=0.10,
        keywords=0.05,
    )
    custom_score = job_matcher.calculate_weighted_match_score(
        technical_skills_score=100,
        experience_score=50,
        projects_score=80,
        education_score=100,
        keywords_score=40,
        weights=custom,
    )
    # 50 + 10 + 12 + 10 + 2 = 84.0
    assert custom_score == 84.0

    with pytest.raises(ValueError, match="sum to 1.0"):
        job_matcher.ScoringWeights(
            technical_skills=0.5, experience=0.5, projects=0.2, education=0.1, keywords=0.1
        )


def test_skill_normalization_equivalents_and_anti_collision() -> None:
    """Equivalent skills normalize identically while Java and JavaScript stay distinct."""
    assert job_matcher.skills_equivalent("Java", "Java Programming") is True
    assert job_matcher.skills_equivalent("JS", "JavaScript") is True
    assert job_matcher.skills_equivalent("React", "React.js") is True
    assert job_matcher.skills_equivalent("Postgres", "PostgreSQL") is True
    assert job_matcher.skills_equivalent("K8s", "Kubernetes") is True

    # Critical anti-collision checks
    assert job_matcher.skills_equivalent("Java", "JavaScript") is False
    assert job_matcher.skills_equivalent("Java Programming", "JS") is False

    # Keyword matching leverages skill normalization and blocks Java<->JavaScript confusion
    equivalent_match = job_matcher.analyze_resume_against_job(
        resume_text="Experienced in JS, React, Java Programming, and Postgres.",
        job_description="Required: JavaScript, React.js, Java, PostgreSQL.",
    )
    assert equivalent_match.keyword_match_score == 100.0
    assert equivalent_match.missing_keywords == []

    collision_check = job_matcher.analyze_resume_against_job(
        resume_text="5 years building Spring Boot apps with Java Programming.",
        job_description="Looking for JavaScript and React.js frontend engineer.",
    )
    assert collision_check.matched_keywords == []
    assert "javascript" in collision_check.missing_keywords


def test_keyword_stuffing_does_not_inflate_score() -> None:
    """Repeating matched terms excessively must not inflate score beyond true JD coverage."""
    stuffed = ("Python " * 50) + "SQL"
    jd = "Need Python SQL Docker Kubernetes AWS"
    result = job_matcher.analyze_resume_against_job(stuffed, jd)
    assert result.total_jd_keywords == 5
    assert result.matched_keywords == ["python", "sql"]
    assert result.keyword_match_score == 40.0


def test_gemini_validation_recomputes_score_and_rejects_bad_scores(
    sample_analysis_payload: dict,
) -> None:
    """Schema recomputes inconsistent overall match_score and rejects out-of-range/bool values."""
    # Even if Gemini returned an arbitrary 33.0 overall score, formula aligns it to components
    sample_analysis_payload["match_score"] = 33.0
    parsed = job_matcher._parse_and_validate_response(json.dumps(sample_analysis_payload))
    assert parsed.match_score == 84.8

    # Equivalent skills in matched_skills remove false duplicate from missing_skills
    sample_analysis_payload["matched_skills"] = ["JavaScript", "React"]
    sample_analysis_payload["missing_skills"] = ["JS", "React.js", "Docker"]
    deduped = job_matcher._parse_and_validate_response(json.dumps(sample_analysis_payload))
    assert deduped.missing_skills == ["Docker"]

    for bad_score in (-1, 105, True, "N/A", None):
        bad_payload = dict(sample_analysis_payload)
        bad_payload["technical_skills_score"] = bad_score
        with pytest.raises(job_matcher.GeminiValidationError, match="schema validation"):
            job_matcher._parse_and_validate_response(json.dumps(bad_payload))


def _make_mock_payload(
    *,
    tech: float,
    exp: float,
    proj: float,
    edu: float,
    kw: float,
    matched: list[str],
    missing: list[str],
    relevant_exp: list[str],
    summary: str,
) -> str:
    return json.dumps(
        {
            "match_score": 0,  # Intentionally zero to verify deterministic recalculation
            "technical_skills_score": tech,
            "experience_score": exp,
            "projects_score": proj,
            "education_score": edu,
            "keywords_score": kw,
            "matched_skills": matched,
            "missing_skills": missing,
            "relevant_experience": relevant_exp,
            "project_analysis": ["Project evaluation evidence from resume."],
            "strengths": ["Evidence-backed resume strength."],
            "weaknesses": ["Evidence-backed gap relative to JD."],
            "recommendations": ["Targeted improvement suggestion."],
            "summary": summary,
            "score_explanations": {
                "technical_skills": f"Tech coverage scored {tech}%.",
                "experience": f"Experience relevance scored {exp}%.",
                "projects": f"Projects scored {proj}%.",
                "education": f"Education scored {edu}%.",
                "keywords": f"Contextual keywords scored {kw}%.",
            },
            "interview_questions": [
                "Question 1?",
                "Question 2?",
                "Question 3?",
                "Question 4?",
                "Question 5?",
            ],
        }
    )


def test_scoring_scenarios_high_unrelated_fresher_moderate() -> None:
    """Verify high-fit, unrelated, entry-level fresher, and moderate resumes score distinctly."""
    def _run_with_mock(resume: str, jd: str, raw_json: str) -> job_matcher.GeminiAnalysisResult:
        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(text=raw_json)
        with patch.object(job_matcher, "_load_api_key", return_value="fake-key"), \
             patch.object(job_matcher.genai, "Client", return_value=client):
            return job_matcher.analyze_resume_with_gemini(resume, jd)

    # Test 1: Highly relevant resume vs matching JD -> High score
    high_res = _run_with_mock(
        "Senior Python FastAPI Docker AWS PostgreSQL Engineer (5 yrs)",
        "Hiring Senior Python FastAPI Docker AWS PostgreSQL Engineer",
        _make_mock_payload(
            tech=92, exp=90, proj=88, edu=90, kw=85,
            matched=["Python", "FastAPI", "Docker", "AWS", "PostgreSQL"],
            missing=[],
            relevant_exp=["5 yrs backend engineering matching FastAPI/AWS JD."],
            summary="Strong end-to-end fit across stack and experience.",
        ),
    )
    assert high_res.match_score == 89.8  # 32.2 + 22.5 + 17.6 + 9.0 + 8.5

    # Test 2: Unrelated technical skills -> Low score
    low_res = _run_with_mock(
        "Embedded C++ PLC & VHDL Firmware Engineer",
        "Hiring React TypeScript GraphQL Frontend Designer",
        _make_mock_payload(
            tech=10, exp=15, proj=15, edu=60, kw=10,
            matched=[],
            missing=["React", "TypeScript", "GraphQL"],
            relevant_exp=[],
            summary="Minimal overlap; embedded hardware resume does not match frontend React JD.",
        ),
    )
    assert low_res.match_score == 17.2  # round(17.25, 1) -> 17.2

    # Test 3: Fresher resume vs entry-level JD -> Fair score without senior experience penalty
    fresher_res = _run_with_mock(
        "B.Tech CS 2026 Fresher; Python, React, PostgreSQL projects; 2-month internship",
        "Entry-Level Software Engineer (0-1 years); fresher graduates welcome",
        _make_mock_payload(
            tech=80, exp=75, proj=85, edu=95, kw=75,
            matched=["Python", "React", "PostgreSQL"],
            missing=["Docker"],
            relevant_exp=["2-month software internship aligns with entry-level expectations."],
            summary="Strong entry-level alignment backed by projects and CS degree.",
        ),
    )
    assert fresher_res.match_score == 80.8  # 28 + 18.75 + 17 + 9.5 + 7.5

    # Test 4: Partial match with several missing requirements -> Moderate score
    mod_res = _run_with_mock(
        "Python & SQL Data Analyst (2 yrs)",
        "Cloud Data Engineer: Python, SQL, Spark, Kafka, Airflow, AWS Redshift",
        _make_mock_payload(
            tech=50, exp=55, proj=50, edu=80, kw=50,
            matched=["Python", "SQL"],
            missing=["Spark", "Kafka", "Airflow", "AWS Redshift"],
            relevant_exp=["2 yrs SQL reporting; lacks distributed streaming pipelines."],
            summary="Moderate fit on Python/SQL; missing big-data pipeline stack.",
        ),
    )
    assert 40.0 <= mod_res.match_score < 70.0
    assert high_res.match_score > fresher_res.match_score > mod_res.match_score > low_res.match_score
    assert "fresher" in job_matcher._GEMINI_SYSTEM_INSTRUCTION.lower()


def test_minimal_fourteen_key_section3_payload_validates() -> None:
    """Exact 14-key Gemini schema without interview_questions also validates and computes match_score."""
    payload = {
        "match_score": 0,
        "technical_skills_score": 70,
        "experience_score": 60,
        "projects_score": 80,
        "education_score": 90,
        "keywords_score": 75,
        "matched_skills": ["Python", "SQL"],
        "missing_skills": ["Kafka"],
        "relevant_experience": ["Backend intern"],
        "project_analysis": ["Built REST service"],
        "strengths": ["Solid Python foundation"],
        "weaknesses": ["No streaming experience"],
        "recommendations": ["Add Kafka hands-on project"],
        "summary": "Solid fit for backend roles with one streaming gap.",
    }
    parsed = job_matcher._parse_and_validate_response(json.dumps(payload))
    # 0.35*70 + 0.25*60 + 0.20*80 + 0.10*90 + 0.10*75 = 24.5 + 15 + 16 + 9 + 7.5 = 72.0
    assert parsed.match_score == 72.0
    assert parsed.interview_questions == []
