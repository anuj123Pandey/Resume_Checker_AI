"""Resume-to-job-description matching and Gemini AI analysis utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, field_validator

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"
GEMINI_TIMEOUT_MS = 12_000
GEMINI_MAX_OUTPUT_TOKENS = 1200
MAX_RETRIES = 1
RETRY_BASE_DELAY_SECONDS = 0.5
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({500, 502, 503, 504})
_ENV_PATH = Path(__file__).resolve().parent / ".env"


class JobMatchError(Exception):
    """Raised when resume matching inputs are missing or invalid."""


class GeminiConfigError(JobMatchError):
    """Raised when the Gemini API key is missing or invalidly configured."""


class GeminiAPIError(JobMatchError):
    """Raised when a Gemini API request fails."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        *,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.is_timeout = is_timeout


class GeminiRateLimitError(GeminiAPIError):
    """Raised when Gemini API quota or rate limits (HTTP 429) are exceeded."""


class GeminiValidationError(JobMatchError):
    """Raised when the Gemini response is not valid expected JSON."""


@dataclass(frozen=True)
class MatchResult:
    """Results from comparing extracted resume text against a job description."""

    keyword_match_score: float
    matched_keywords: list[str]
    missing_keywords: list[str]
    total_jd_keywords: int
    resume_word_count: int
    jd_word_count: int


class GeminiAnalysisResult(BaseModel):
    """Validated structured analysis returned by Gemini."""

    relevant_skills_found: list[str] = Field(
        description="Skills explicitly stated in the resume that are relevant to the job."
    )
    required_skills_missing: list[str] = Field(
        description="Skills requested in the job description that are not present in the resume."
    )
    matching_skills: list[str] = Field(
        description="Skills present in both the resume and the job description."
    )
    relevant_project_experience: list[str] = Field(
        description=(
            "Relevant projects or work experience explicitly mentioned in the resume. "
            "Leave empty if none are stated."
        )
    )
    resume_strengths: list[str] = Field(
        description="Key strengths of the resume for this target role."
    )
    resume_weaknesses: list[str] = Field(
        description="Key gaps or weaknesses of the resume for this target role."
    )
    improvement_suggestions: list[str] = Field(
        description="Specific, practical suggestions to improve how the resume presents existing experience."
    )
    interview_questions: list[str] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five relevant interview questions grounded in the resume and job description.",
    )
    _model_used: str = PrivateAttr(default=GEMINI_MODEL)

    @property
    def model_used(self) -> str:
        """Return the Gemini model name that produced this analysis."""
        return self._model_used

    @field_validator(
        "relevant_skills_found",
        "required_skills_missing",
        "matching_skills",
        "relevant_project_experience",
        "resume_strengths",
        "resume_weaknesses",
        "improvement_suggestions",
        "interview_questions",
        mode="before",
    )
    @classmethod
    def _clean_string_list(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings.")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("All list entries must be strings.")
            stripped = item.strip()
            if stripped:
                cleaned.append(stripped)
        return cleaned


_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "am",
        "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "could", "did",
        "do", "does", "doing", "down", "during", "each", "either", "enough",
        "etc", "few", "for", "from", "further", "had", "has", "have", "having",
        "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
        "more", "most", "must", "my", "myself", "need", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "per", "same", "she", "should", "so",
        "some", "such", "than", "that", "the", "their", "theirs", "them",
        "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "very", "was", "we",
        "well", "were", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "within", "without", "would", "you",
        "your", "yours", "yourself", "yourselves",
        # Common generic job posting words
        "ability", "across", "candidate", "company", "description", "duties",
        "experience", "including", "job", "knowledge", "looking", "position",
        "preferred", "required", "requirements", "responsibilities", "role",
        "skills", "strong", "team", "work", "working", "year", "years",
    }
)

_SINGLE_CHAR_SKILLS: frozenset[str] = frozenset({"c", "r"})

_TOKEN_PATTERN = re.compile(
    r"(?:(?<![a-zA-Z0-9])\.[a-zA-Z]|[a-zA-Z0-9])[a-zA-Z0-9+#./-]*"
)
_EDGE_PUNCTUATION_PATTERN = re.compile(r"^[,/\-]+|[.,/\-]+$")
_HAS_LETTER_PATTERN = re.compile(r"[a-z]")


def _extract_keywords(text: str) -> list[str]:
    """Extract deduplicated meaningful keywords while preserving order."""
    seen: set[str] = set()
    keywords: list[str] = []

    for match in _TOKEN_PATTERN.findall(text.lower()):
        token = _EDGE_PUNCTUATION_PATTERN.sub("", match)
        if not token or not _HAS_LETTER_PATTERN.search(token):
            continue
        if len(token) == 1 and token not in _SINGLE_CHAR_SKILLS:
            continue
        if token in _STOP_WORDS:
            continue
        if token not in seen:
            seen.add(token)
            keywords.append(token)

    return keywords


def analyze_resume_against_job(
    resume_text: str,
    job_description: str,
    max_missing_preview: int = 30,
) -> MatchResult:
    """Compare resume text against a job description using keyword overlap.

    Args:
        resume_text: Plain text extracted from the candidate's resume.
        job_description: Target job description text.
        max_missing_preview: Maximum number of missing keywords to return.

    Returns:
        MatchResult containing keyword overlap metrics.

    Raises:
        JobMatchError: If either input is empty or contains no usable keywords.
    """
    cleaned_resume = resume_text.strip()
    cleaned_jd = job_description.strip()

    if not cleaned_resume:
        raise JobMatchError("Resume text cannot be empty.")
    if not cleaned_jd:
        raise JobMatchError("Job description cannot be empty.")

    jd_keywords = _extract_keywords(cleaned_jd)
    if not jd_keywords:
        raise JobMatchError(
            "Could not identify meaningful keywords in the job description. "
            "Please provide a more detailed job description."
        )

    resume_keywords = set(_extract_keywords(cleaned_resume))
    matched = [kw for kw in jd_keywords if kw in resume_keywords]
    missing = [kw for kw in jd_keywords if kw not in resume_keywords]

    score = round((len(matched) / len(jd_keywords)) * 100, 1)

    return MatchResult(
        keyword_match_score=score,
        matched_keywords=matched,
        missing_keywords=missing[:max_missing_preview],
        total_jd_keywords=len(jd_keywords),
        resume_word_count=len(cleaned_resume.split()),
        jd_word_count=len(cleaned_jd.split()),
    )


_GEMINI_SYSTEM_INSTRUCTION = (
    "Factual technical recruiter. Compare resume vs job description strictly using "
    "explicit resume facts—never invent skills, qualifications, experience, or achievements. "
    "Return concise JSON matching the schema: at most 6 brief items per list "
    "(empty relevant_project_experience if none; exactly 5 brief interview_questions)."
)


_PLACEHOLDER_API_KEY = "your_gemini_api_key_here"


def _clean_valid_api_key(value: object) -> str | None:
    """Return a trimmed API key if present and not a placeholder, else None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or cleaned == _PLACEHOLDER_API_KEY:
        return None
    return cleaned


def _load_api_key(
    env_path: Path = _ENV_PATH,
    api_key: str | None = None,
) -> str:
    """Load GEMINI_API_KEY with precedence: OS env > provided secret > local .env."""
    env_key = _clean_valid_api_key(os.getenv("GEMINI_API_KEY"))
    if env_key is not None:
        return env_key

    provided_key = _clean_valid_api_key(api_key)
    if provided_key is not None:
        return provided_key

    load_dotenv(dotenv_path=env_path, override=False)
    dotenv_key = _clean_valid_api_key(os.getenv("GEMINI_API_KEY"))
    if dotenv_key is not None:
        return dotenv_key

    raise GeminiConfigError(
        "GEMINI_API_KEY is missing or not configured. "
        "Set GEMINI_API_KEY in your environment, Streamlit Secrets, or local .env file."
    )


def _sanitize_error_message(message: str, api_key: str) -> str:
    """Ensure the API key cannot appear in any surfaced error text."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def _compact_prompt_text(text: str) -> str:
    """Collapse redundant whitespace/blank lines to avoid wasting prompt tokens."""
    collapsed = re.sub(r"[ \t]+", " ", text.strip())
    return re.sub(r"\n{3,}", "\n\n", collapsed)


def _build_gemini_prompt(resume_text: str, job_description: str) -> str:
    """Construct a compact structured analysis prompt for Gemini."""
    return (
        f"JOB DESCRIPTION:\n{_compact_prompt_text(job_description)}\n\n"
        f"RESUME:\n{_compact_prompt_text(resume_text)}"
    )


def _parse_and_validate_response(raw_text: str | None) -> GeminiAnalysisResult:
    """Parse raw JSON text from Gemini and validate against GeminiAnalysisResult."""
    if not raw_text or not raw_text.strip():
        raise GeminiValidationError("Gemini returned an empty response.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GeminiValidationError(
            "Gemini returned a response that is not valid JSON."
        ) from exc

    if not isinstance(payload, dict):
        raise GeminiValidationError("Gemini JSON response must be a JSON object.")

    try:
        return GeminiAnalysisResult.model_validate(payload)
    except ValidationError as exc:
        raise GeminiValidationError(
            f"Gemini JSON response failed schema validation: {exc.errors()[0]['msg']}"
        ) from exc


def _notify_status(
    status_callback: Callable[[str], None] | None,
    message: str,
) -> None:
    """Safely emit a status message to an optional UI callback."""
    if status_callback is not None:
        status_callback(message)


def _extract_status_code(exc: genai_errors.APIError) -> int | None:
    """Extract numeric HTTP status code from a google-genai APIError."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"\b(4\d{2}|5\d{2})\b", str(exc))
    if match:
        return int(match.group(1))
    if "UNAVAILABLE" in str(exc).upper():
        return 503
    return None


def _is_timeout_error(exc: Exception) -> bool:
    """Return True if an exception represents a request or transport timeout."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "timeout" in name or "timed out" in message or "deadline_exceeded" in message


def _verify_model_available(
    client: genai.Client,
    model_name: str,
    api_key: str,
) -> tuple[bool, str | None]:
    """Verify that the specified Gemini model is available to the configured API key."""
    try:
        model_info = client.models.get(model=model_name)
    except Exception as exc:
        return False, _sanitize_error_message(str(exc), api_key)

    supported_actions = getattr(model_info, "supported_actions", None)
    if supported_actions and "generateContent" not in supported_actions:
        return False, f"Model '{model_name}' does not support generateContent."

    return True, None


def _should_fallback_from_primary(err: GeminiAPIError) -> bool:
    """Return True if a primary-model failure warrants switching to the fallback model."""
    if isinstance(err, GeminiRateLimitError):
        return False
    return err.status_code in RETRYABLE_STATUS_CODES or err.is_timeout


def _generate_with_retries(
    *,
    client: genai.Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
    api_key: str,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
    status_callback: Callable[[str], None] | None = None,
) -> object:
    """Call generate_content with bounded exponential-backoff retries on transient errors."""
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        _notify_status(
            status_callback,
            f"Running attempt {attempt}/{total_attempts} with '{model}'...",
        )
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            status_code = _extract_status_code(exc)
            safe_msg = _sanitize_error_message(str(exc), api_key)

            if status_code == 429:
                raise GeminiRateLimitError(
                    "Gemini API quota or rate limit exceeded (429). "
                    f"Please wait before retrying or check your API quota: {safe_msg}",
                    status_code=429,
                ) from exc

            is_timeout = status_code == 504 or _is_timeout_error(exc)
            if status_code in RETRYABLE_STATUS_CODES and attempt < total_attempts:
                delay = base_delay * (2 ** (attempt - 1))
                _notify_status(
                    status_callback,
                    f"Model '{model}' returned temporary error ({status_code}). "
                    f"Retrying in {delay:g}s (retry {attempt}/{max_retries})...",
                )
                time.sleep(delay)
                continue

            if is_timeout:
                raise GeminiAPIError(
                    f"Gemini API request timed out for '{model}': {safe_msg}",
                    status_code=status_code,
                    is_timeout=True,
                ) from exc

            raise GeminiAPIError(
                f"Gemini API request failed for '{model}': {safe_msg}",
                status_code=status_code,
            ) from exc
        except Exception as exc:
            safe_msg = _sanitize_error_message(str(exc), api_key)
            if _is_timeout_error(exc):
                if attempt < total_attempts:
                    delay = base_delay * (2 ** (attempt - 1))
                    _notify_status(
                        status_callback,
                        f"Model '{model}' timed out. "
                        f"Retrying in {delay:g}s (retry {attempt}/{max_retries})...",
                    )
                    time.sleep(delay)
                    continue
                raise GeminiAPIError(
                    f"Gemini API request timed out for '{model}' after {total_attempts} "
                    f"attempts ({GEMINI_TIMEOUT_MS // 1000}s limit): {safe_msg}",
                    is_timeout=True,
                ) from exc

            raise GeminiAPIError(
                f"Unexpected error communicating with Gemini API ({model}): {safe_msg}"
            ) from exc

    raise GeminiAPIError(f"Gemini API request failed for '{model}' after retries.")


def analyze_resume_with_gemini(
    resume_text: str,
    job_description: str,
    status_callback: Callable[[str], None] | None = None,
    api_key: str | None = None,
) -> GeminiAnalysisResult:
    """Analyze a resume against a job description using Gemini AI.

    Retries temporary API errors (500, 502, 503, 504, and timeouts) up to
    MAX_RETRIES times with exponential backoff, and falls back to
    GEMINI_FALLBACK_MODEL when the primary model fails all bounded retries
    due to a transient error or timeout.

    Args:
        resume_text: Plain text extracted from the candidate's PDF resume.
        job_description: Target job description text.
        status_callback: Optional callback invoked with live retry/fallback status text.
        api_key: Optional API key fallback (for example from Streamlit Secrets)
            used if GEMINI_API_KEY is not already set in the OS environment.

    Returns:
        Validated GeminiAnalysisResult containing structured AI insights.

    Raises:
        JobMatchError: If inputs are empty.
        GeminiConfigError: If GEMINI_API_KEY is missing or unset.
        GeminiRateLimitError: If Gemini API quota/rate limit (429) is exceeded.
        GeminiAPIError: If the Gemini API request fails on primary and fallback models.
        GeminiValidationError: If the response is not valid structured JSON.
    """
    cleaned_resume = resume_text.strip()
    cleaned_jd = job_description.strip()

    if not cleaned_resume:
        raise JobMatchError("Resume text cannot be empty.")
    if not cleaned_jd:
        raise JobMatchError("Job description cannot be empty.")

    resolved_api_key = _load_api_key(api_key=api_key)
    client = genai.Client(api_key=resolved_api_key)

    config = types.GenerateContentConfig(
        system_instruction=_GEMINI_SYSTEM_INSTRUCTION,
        temperature=0.2,
        max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        response_mime_type="application/json",
        response_schema=GeminiAnalysisResult,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
    )
    prompt = _build_gemini_prompt(cleaned_resume, cleaned_jd)

    model_used = GEMINI_MODEL

    try:
        response = _generate_with_retries(
            client=client,
            model=GEMINI_MODEL,
            contents=prompt,
            config=config,
            api_key=resolved_api_key,
            status_callback=status_callback,
        )
    except GeminiAPIError as primary_err:
        if not _should_fallback_from_primary(primary_err):
            raise

        failure_reason = (
            f"status {primary_err.status_code}"
            if primary_err.status_code is not None
            else "timeout"
        )
        _notify_status(
            status_callback,
            f"Primary model '{GEMINI_MODEL}' failed after {MAX_RETRIES} retries "
            f"({failure_reason}). Checking fallback model '{GEMINI_FALLBACK_MODEL}'...",
        )
        is_available, reason = _verify_model_available(
            client, GEMINI_FALLBACK_MODEL, resolved_api_key
        )
        if not is_available:
            detail = f" ({reason})" if reason else ""
            raise GeminiAPIError(
                f"Primary model '{GEMINI_MODEL}' failed after {MAX_RETRIES} retries "
                f"({failure_reason}), and fallback model '{GEMINI_FALLBACK_MODEL}' "
                f"is unavailable for your API key{detail}.",
                status_code=primary_err.status_code,
                is_timeout=primary_err.is_timeout,
            ) from primary_err

        _notify_status(
            status_callback,
            f"Fallback model '{GEMINI_FALLBACK_MODEL}' is available. Switching to fallback model...",
        )
        model_used = GEMINI_FALLBACK_MODEL
        try:
            response = _generate_with_retries(
                client=client,
                model=GEMINI_FALLBACK_MODEL,
                contents=prompt,
                config=config,
                api_key=resolved_api_key,
                status_callback=status_callback,
            )
        except GeminiAPIError as fallback_err:
            if isinstance(fallback_err, GeminiRateLimitError):
                raise
            raise GeminiAPIError(
                f"Both primary model '{GEMINI_MODEL}' ({failure_reason}) and fallback "
                f"model '{GEMINI_FALLBACK_MODEL}' failed. Fallback error: {fallback_err}",
                status_code=fallback_err.status_code,
                is_timeout=fallback_err.is_timeout,
            ) from fallback_err

    result = _parse_and_validate_response(getattr(response, "text", None))
    result._model_used = model_used
    return result
