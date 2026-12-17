"""Resume-to-job-description matching and Gemini AI analysis utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable, Mapping

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"
GEMINI_TIMEOUT_MS = 12_000
GEMINI_MAX_OUTPUT_TOKENS = 2048
MAX_RETRIES = 1
RETRY_BASE_DELAY_SECONDS = 0.5
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({500, 502, 503, 504})
_ENV_PATH = Path(__file__).resolve().parent / ".env"

# Configurable weighted scoring rubric (must sum to 1.0):
# A. Technical Skills (35%), B. Relevant Experience (25%),
# C. Projects & Practical Implementation (20%), D. Education (10%),
# E. Job-Specific Keywords & Responsibilities (10%).
DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "technical_skills": 0.35,
    "experience": 0.25,
    "projects": 0.20,
    "education": 0.10,
    "keywords": 0.10,
}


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
class ScoringWeights:
    """Configurable dimension weights for calculating the overall resume match score."""

    technical_skills: float = DEFAULT_SCORING_WEIGHTS["technical_skills"]
    experience: float = DEFAULT_SCORING_WEIGHTS["experience"]
    projects: float = DEFAULT_SCORING_WEIGHTS["projects"]
    education: float = DEFAULT_SCORING_WEIGHTS["education"]
    keywords: float = DEFAULT_SCORING_WEIGHTS["keywords"]

    def __post_init__(self) -> None:
        values = (
            self.technical_skills,
            self.experience,
            self.projects,
            self.education,
            self.keywords,
        )
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in values
        ):
            raise ValueError("All scoring weights must be non-negative finite numbers.")
        total = sum(values)
        if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(f"Scoring weights must sum to 1.0 (got {total:.4f}).")

    def as_dict(self) -> dict[str, float]:
        """Return configured weights as a plain dictionary."""
        return {
            "technical_skills": float(self.technical_skills),
            "experience": float(self.experience),
            "projects": float(self.projects),
            "education": float(self.education),
            "keywords": float(self.keywords),
        }


def calculate_weighted_match_score(
    *,
    technical_skills_score: float,
    experience_score: float,
    projects_score: float,
    education_score: float,
    keywords_score: float,
    weights: ScoringWeights | Mapping[str, float] | None = None,
) -> float:
    """Compute transparent weighted overall match percentage from component scores (0-100)."""
    if weights is None:
        resolved = ScoringWeights()
    elif isinstance(weights, ScoringWeights):
        resolved = weights
    else:
        resolved = ScoringWeights(
            technical_skills=weights["technical_skills"],
            experience=weights["experience"],
            projects=weights["projects"],
            education=weights["education"],
            keywords=weights["keywords"],
        )

    components = {
        "technical_skills": technical_skills_score,
        "experience": experience_score,
        "projects": projects_score,
        "education": education_score,
        "keywords": keywords_score,
    }
    for name, val in components.items():
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or not (0.0 <= float(val) <= 100.0)
        ):
            raise ValueError(f"Component score '{name}' must be between 0 and 100 (got {val!r}).")

    weight_map = resolved.as_dict()
    weighted_sum = sum(float(components[k]) * weight_map[k] for k in weight_map)
    return round(weighted_sum, 1)


@dataclass(frozen=True)
class MatchResult:
    """Results from comparing extracted resume text against a job description."""

    keyword_match_score: float
    matched_keywords: list[str]
    missing_keywords: list[str]
    total_jd_keywords: int
    resume_word_count: int
    jd_word_count: int


class ScoreExplanations(BaseModel):
    """Evidence-backed explanation for each weighted evaluation dimension."""

    technical_skills: str = Field(
        default="",
        description="Evidence from resume and JD explaining technical_skills_score.",
    )
    experience: str = Field(
        default="",
        description="Evidence from resume and JD explaining experience_score and role level fit.",
    )
    projects: str = Field(
        default="",
        description="Evidence explaining projects_score and practical implementation relevance.",
    )
    education: str = Field(
        default="",
        description="Evidence explaining education_score, coursework, and certifications.",
    )
    keywords: str = Field(
        default="",
        description="Evidence explaining keywords_score and contextual responsibility overlap.",
    )

    @field_validator(
        "technical_skills",
        "experience",
        "projects",
        "education",
        "keywords",
        mode="before",
    )
    @classmethod
    def _clean_text(cls, value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("Explanation must be a string.")
        return value.strip()


def _clean_string_items(value: object) -> list[str]:
    """Validate and trim a JSON array of strings."""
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


class GeminiAnalysisResult(BaseModel):
    """Validated structured analysis returned by Gemini with transparent weighted scoring."""

    match_score: float = Field(
        description="Weighted overall match score (0-100) computed from the 5 component scores."
    )
    technical_skills_score: float = Field(
        description="Technical skills match score (0-100, weight 35%)."
    )
    experience_score: float = Field(
        description="Relevant experience match score (0-100, weight 25%), adapted to role seniority."
    )
    projects_score: float = Field(
        description="Projects and practical implementation score (0-100, weight 20%)."
    )
    education_score: float = Field(
        description="Education, coursework, and certifications match score (0-100, weight 10%)."
    )
    keywords_score: float = Field(
        description="Contextual JD keywords and responsibilities coverage score (0-100, weight 10%)."
    )
    matched_skills: list[str] = Field(
        description="Skills present in both the resume and JD (including verified equivalents)."
    )
    missing_skills: list[str] = Field(
        description="Required or important JD skills not evidenced in the resume."
    )
    relevant_experience: list[str] = Field(
        description="Relevant internships/work experience from the resume with evidence. Empty if none."
    )
    project_analysis: list[str] = Field(
        description="Evaluation of relevant resume projects, tech stack, and practical capabilities."
    )
    strengths: list[str] = Field(
        description="Evidence-backed strengths of the resume for this target role."
    )
    weaknesses: list[str] = Field(
        description="Evidence-backed gaps or weaknesses relative to the job description."
    )
    recommendations: list[str] = Field(
        description="Specific, practical actions to improve resume alignment."
    )
    summary: str = Field(
        description="Concise executive assessment summarizing overall fit and scoring rationale."
    )
    score_explanations: ScoreExplanations = Field(
        default_factory=ScoreExplanations,
        description="Concise evidence explaining why each dimension score was assigned.",
    )
    relevant_skills_found: list[str] = Field(
        default_factory=list,
        description="Additional relevant technical skills explicitly found in the resume.",
    )
    interview_questions: list[str] = Field(
        default_factory=list,
        description="Five targeted interview questions grounded in the resume and job description.",
    )
    _model_used: str = PrivateAttr(default=GEMINI_MODEL)

    @property
    def model_used(self) -> str:
        """Return the Gemini model name that produced this analysis."""
        return self._model_used

    # Backward-compatible property aliases preserved for callers & existing tests
    @property
    def matching_skills(self) -> list[str]:
        return self.matched_skills

    @property
    def required_skills_missing(self) -> list[str]:
        return self.missing_skills

    @property
    def relevant_project_experience(self) -> list[str]:
        return self.project_analysis if self.project_analysis else self.relevant_experience

    @property
    def resume_strengths(self) -> list[str]:
        return self.strengths

    @property
    def resume_weaknesses(self) -> list[str]:
        return self.weaknesses

    @property
    def improvement_suggestions(self) -> list[str]:
        return self.recommendations

    @model_validator(mode="before")
    @classmethod
    def _track_and_normalize_aliases(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        alias_pairs = (
            ("matching_skills", "matched_skills"),
            ("required_skills_missing", "missing_skills"),
            ("resume_strengths", "strengths"),
            ("resume_weaknesses", "weaknesses"),
            ("improvement_suggestions", "recommendations"),
            ("relevant_project_experience", "project_analysis"),
        )
        for legacy_key, primary_key in alias_pairs:
            if primary_key not in updated and legacy_key in updated:
                updated[primary_key] = updated[legacy_key]
        return updated

    @field_validator(
        "match_score",
        "technical_skills_score",
        "experience_score",
        "projects_score",
        "education_score",
        "keywords_score",
        mode="before",
    )
    @classmethod
    def _validate_percentage(cls, value: object) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not (0.0 <= float(value) <= 100.0)
        ):
            raise ValueError("Score must be a finite number between 0 and 100.")
        return round(float(value), 1)

    @field_validator(
        "matched_skills",
        "missing_skills",
        "relevant_experience",
        "project_analysis",
        "strengths",
        "weaknesses",
        "recommendations",
        "relevant_skills_found",
        mode="before",
    )
    @classmethod
    def _clean_string_list(cls, value: object) -> list[str]:
        return _clean_string_items(value)

    @field_validator("interview_questions", mode="before")
    @classmethod
    def _validate_interview_questions(
        cls, value: object, info: ValidationInfo
    ) -> list[str]:
        cleaned = _clean_string_items(value)
        if len(cleaned) != 5:
            raise ValueError("Expected exactly 5 non-empty interview questions.")
        return cleaned

    @field_validator("summary", mode="before")
    @classmethod
    def _validate_summary(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Summary must be a non-empty string.")
        return value.strip()

    @model_validator(mode="after")
    def _reconcile_weighted_score_and_skills(self) -> GeminiAnalysisResult:
        """Compute canonical weighted match_score from components and dedupe skill conflicts."""
        self.match_score = calculate_weighted_match_score(
            technical_skills_score=self.technical_skills_score,
            experience_score=self.experience_score,
            projects_score=self.projects_score,
            education_score=self.education_score,
            keywords_score=self.keywords_score,
        )
        matched_norm = {normalize_skill(s) for s in self.matched_skills if normalize_skill(s)}
        if matched_norm and self.missing_skills:
            self.missing_skills = [
                skill
                for skill in self.missing_skills
                if normalize_skill(skill) not in matched_norm
            ]
        return self


class _GeminiResponseSchema(GeminiAnalysisResult):
    """Strict API response schema requiring score_explanations and 5 interview questions."""

    score_explanations: ScoreExplanations = Field(
        description="Evidence from resume and JD explaining each of the 5 dimension scores."
    )
    interview_questions: list[str] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five relevant interview questions grounded in the resume and job description.",
    )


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
        # Additional boilerplate job-posting words that dilute keyword scoring
        "benefits", "collaborate", "collaboration", "communication", "compensation",
        "competitive", "culture", "detail-oriented", "dynamic", "employer",
        "environment", "equal", "excellent", "fast-paced", "great", "ideal",
        "inclusive", "mission", "motivated", "nice", "opportunity", "passion",
        "passionate", "plus", "problem-solving", "qualifications", "seeking",
        "self-motivated", "similar", "teamwork", "values", "verbal", "written",
    }
)

_SINGLE_CHAR_SKILLS: frozenset[str] = frozenset({"c", "r"})

# Exact normalized skill alias map (keys must be lowercase whole tokens/phrases).
_SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ecmascript": "javascript",
    "javascript programming": "javascript",
    "ts": "typescript",
    "typescript programming": "typescript",
    "java programming": "java",
    "core java": "java",
    "py": "python",
    "python3": "python",
    "python programming": "python",
    "c++ programming": "c++",
    "cpp": "c++",
    "csharp": "c#",
    "c# programming": "c#",
    "dotnet": ".net",
    "asp.net": ".net",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "nextjs": "next.js",
    "vuejs": "vue",
    "vue.js": "vue",
    "angularjs": "angular",
    "angular.js": "angular",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "golang": "go",
    "go programming": "go",
    "mongo": "mongodb",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "restful": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "rest apis": "rest api",
    "springboot": "spring boot",
    "tailwind": "tailwind css",
    "tailwindcss": "tailwind css",
    "ml": "machine learning",
    "dl": "deep learning",
}

# Ordered longest-first boundary patterns for normalizing multi-word skill phrases in prose.
_MULTIWORD_SKILL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bamazon\s+web\s+services\b"), "aws"),
    (re.compile(r"\bgoogle\s+cloud(?:\s+platform)?\b"), "gcp"),
    (re.compile(r"\bjava\s+programming\b"), "java"),
    (re.compile(r"\bjavascript\s+programming\b"), "javascript"),
    (re.compile(r"\btypescript\s+programming\b"), "typescript"),
    (re.compile(r"\bpython\s+programming\b"), "python"),
    (re.compile(r"\bgo\s+programming\b"), "go"),
    (re.compile(r"\bcore\s+java\b"), "java"),
    (re.compile(r"\breact\s*\.?\s*js\b"), "react"),
    (re.compile(r"\bnode\s*\.?\s*js\b"), "node.js"),
    (re.compile(r"\bnext\s*\.?\s*js\b"), "next.js"),
    (re.compile(r"\bvue\s*\.?\s*js\b"), "vue"),
    (re.compile(r"\bangular\s*\.?\s*js\b"), "angular"),
    (re.compile(r"\btailwind\s+css\b"), "tailwind"),
    (re.compile(r"\bci[\s/]+cd\b"), "ci/cd"),
)

_TOKEN_PATTERN = re.compile(
    r"(?:(?<![a-zA-Z0-9])\.[a-zA-Z]|[a-zA-Z0-9])[a-zA-Z0-9+#./-]*"
)
_EDGE_PUNCTUATION_PATTERN = re.compile(r"^[,/\-]+|[.,/\-]+$")
_HAS_LETTER_PATTERN = re.compile(r"[a-z]")


def normalize_skill(skill: str) -> str:
    """Normalize a skill label safely without substring collisions (e.g. Java != JavaScript)."""
    cleaned = re.sub(r"\s+", " ", skill.strip().lower())
    cleaned = _EDGE_PUNCTUATION_PATTERN.sub("", cleaned)
    if not cleaned:
        return ""
    if cleaned in _SKILL_ALIASES:
        return _SKILL_ALIASES[cleaned]
    # Handle generic "<tech> programming" cleanly when base token is valid
    if cleaned.endswith(" programming"):
        base = cleaned[: -len(" programming")].strip()
        if base:
            return _SKILL_ALIASES.get(base, base)
    return cleaned


def skills_equivalent(skill_a: str, skill_b: str) -> bool:
    """Return True when two skill names refer to the same canonical technology."""
    norm_a = normalize_skill(skill_a)
    norm_b = normalize_skill(skill_b)
    return bool(norm_a and norm_a == norm_b)


def _normalize_text_for_keywords(text: str) -> str:
    """Replace known multi-word skill phrases in prose before tokenization."""
    normalized = text.lower()
    for pattern, canonical in _MULTIWORD_SKILL_PATTERNS:
        normalized = pattern.sub(canonical, normalized)
    return normalized


def _extract_keywords(text: str) -> list[str]:
    """Extract deduplicated normalized keywords while preserving order."""
    seen: set[str] = set()
    keywords: list[str] = []

    prepared = _normalize_text_for_keywords(text)
    for match in _TOKEN_PATTERN.findall(prepared):
        raw_token = _EDGE_PUNCTUATION_PATTERN.sub("", match)
        if not raw_token or not _HAS_LETTER_PATTERN.search(raw_token):
            continue
        if len(raw_token) == 1 and raw_token not in _SINGLE_CHAR_SKILLS:
            continue
        if raw_token in _STOP_WORDS:
            continue
        token = _SKILL_ALIASES.get(raw_token, raw_token)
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
    "You are a factual technical recruiter evaluating a complete resume against a complete job description.\n"
    "Strict rules:\n"
    "1. Read EVERY section of the resume and job description thoroughly. Never invent qualifications, dates, or skills.\n"
    "2. Score each dimension independently from 0 to 100 using ONLY observed resume evidence:\n"
    "   - technical_skills_score (35% weight): Coverage of required technical skills. Treat known equivalents as matches "
    "(Java == Java Programming, JS == JavaScript, React == React.js, Node == Node.js, Postgres == PostgreSQL, K8s == Kubernetes). "
    "Never conflate distinct technologies (Java != JavaScript). Credit clearly transferable skills fairly without inflating.\n"
    "   - experience_score (25% weight): Relevance of internships/jobs and responsibilities to the JD. Do not reward unrelated domains equally. "
    "Role adaptation: if the JD is entry-level, fresher, graduate, or internship and does not require years of industry experience, "
    "evaluate academic projects/internships/readiness fairly without penalizing lack of senior experience.\n"
    "   - projects_score (20% weight): Relevant projects, tech stack depth, and practical proof of required capabilities.\n"
    "   - education_score (10% weight): Degree, relevant coursework, and certifications relative to JD requirements.\n"
    "   - keywords_score (10% weight): Contextual presence of role responsibilities and domain terms; ignore isolated keyword stuffing.\n"
    "3. Set match_score to exact weighted sum: 0.35*technical_skills + 0.25*experience + 0.20*projects + 0.10*education + 0.10*keywords. "
    "Avoid defaulting to 33% or any middle number—use low (0-30) for mismatches, moderate (40-69) for partial gaps, high (70-95+) for strong fit.\n"
    "4. Provide concrete resume & JD evidence in score_explanations, matched_skills, missing_skills, relevant_experience, "
    "project_analysis, strengths, weaknesses, recommendations, summary, and 5 grounded interview_questions."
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
        response_schema=_GeminiResponseSchema,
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
