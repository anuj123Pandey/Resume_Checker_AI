"""Standalone PDF ATS compatibility and structural hygiene evaluator.

Independent of Streamlit and job-description matching/Gemini scoring.
Evaluates PDF readability, contact hygiene, standard resume sections,
layout risks (multi-column geometry, tables, fragmented blocks, and
image-dependent pages), and content structure with transparent point-by-point
explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import pymupdf

MAX_READABILITY_SCORE = 20
MAX_CONTACT_SCORE = 15
MAX_SECTIONS_SCORE = 20
MAX_LAYOUT_SCORE = 25
MAX_STRUCTURE_SCORE = 20
TOTAL_MAX_SCORE = (
    MAX_READABILITY_SCORE
    + MAX_CONTACT_SCORE
    + MAX_SECTIONS_SCORE
    + MAX_LAYOUT_SCORE
    + MAX_STRUCTURE_SCORE
)

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_CANDIDATE_PATTERN = re.compile(r"(?:\+?\d[\d\s().\-]{7,}\d)")
_PROFILE_URL_PATTERN = re.compile(
    r"(?:https?://\S+|(?:www\.)?(?:linkedin\.com/in|github\.com|gitlab\.com|portfolio)[^\s]*)",
    re.IGNORECASE,
)
_BULLET_LINE_PATTERN = re.compile(r"^\s*(?:[-*•▪◦‣–]|\d+[.)])\s+\S+")

_SECTION_PATTERNS: dict[str, tuple[re.Pattern[str], int]] = {
    "experience": (
        re.compile(
            r"^(?:work\s+experience|professional\s+experience|experience|employment(?:\s+history)?|"
            r"work\s+history|career\s+history|internships?)\b",
            re.IGNORECASE,
        ),
        5,
    ),
    "education": (
        re.compile(
            r"^(?:education|academic\s+background|academic\s+qualifications|qualifications|academics)\b",
            re.IGNORECASE,
        ),
        5,
    ),
    "skills": (
        re.compile(
            r"^(?:technical\s+skills|core\s+competencies|skills(?:\s*&\s*tools)?|"
            r"technologies|tech\s+stack)\b",
            re.IGNORECASE,
        ),
        5,
    ),
    "projects_or_summary": (
        re.compile(
            r"^(?:projects|key\s+projects|personal\s+projects|academic\s+projects|"
            r"professional\s+summary|summary|profile|objective|certifications?)\b",
            re.IGNORECASE,
        ),
        5,
    ),
}

_SUPPORTED_CHECKS: tuple[str, ...] = (
    "PDF unlock status, selectable text availability, and garbled-character ratio (PyMuPDF)",
    "Contact information presence (email format, phone number format, and profile/link URLs)",
    "Standard resume section headings (Experience, Education, Skills, Projects/Summary)",
    "Layout geometry checks for multi-column blocks, tables, fragmented blocks, and image-dependent pages",
    "Extracted text structure, line density, and bullet formatting",
)

_UNSUPPORTED_LIMITATIONS: tuple[str, ...] = (
    "Does not simulate proprietary vendor ATS parsers (e.g., Workday, Greenhouse, Lever, or Taleo).",
    "PyMuPDF geometry cannot reliably detect every visual formatting issue (e.g., custom fonts, color contrast, or decorative styling).",
    "OCR is not executed on embedded images; image dependency is inferred only when large images coincide with sparse selectable text.",
    "Evaluates PDF documents only in this version (DOCX/RTF formatting is not inspected).",
)


class ATSEvaluationError(Exception):
    """Raised when an uploaded PDF cannot be inspected for ATS compatibility."""


@dataclass(frozen=True)
class ATSCheckResult:
    """Result for a single explainable ATS compatibility dimension."""

    name: str
    status: str  # "pass", "warn", or "fail"
    score: int
    max_score: int
    details: str
    deductions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ATSEvaluationResult:
    """Complete explainable ATS compatibility evaluation report."""

    ats_score: float
    status_label: str
    checks: list[ATSCheckResult]
    warnings: list[str]
    suggestions: list[str]
    supported_checks: list[str] = field(default_factory=lambda: list(_SUPPORTED_CHECKS))
    unsupported_limitations: list[str] = field(
        default_factory=lambda: list(_UNSUPPORTED_LIMITATIONS)
    )


def _status_for_points(score: int, max_score: int) -> str:
    if max_score <= 0:
        return "warn"
    ratio = score / max_score
    if ratio >= 0.8:
        return "pass"
    if ratio >= 0.5:
        return "warn"
    return "fail"


def _evaluate_readability(
    page_texts: list[str], combined_text: str
) -> tuple[ATSCheckResult, list[str], list[str]]:
    score = MAX_READABILITY_SCORE
    deductions: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    total_chars = len(combined_text)
    words = combined_text.split()
    word_count = len(words)
    page_count = len(page_texts)

    if total_chars == 0 or word_count == 0:
        raise ATSEvaluationError(
            "No selectable text could be extracted from this PDF for ATS evaluation."
        )

    # Check garbled / replacement characters or unexpected control characters
    bad_chars = sum(
        1
        for ch in combined_text
        if ch == "\ufffd" or (ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    )
    bad_ratio = bad_chars / max(total_chars, 1)
    if bad_chars > 0 and bad_ratio > 0.01:
        score -= 8
        reason = (
            f"-8 pts: Detected {bad_chars} unreadable/replacement characters "
            f"({bad_ratio * 100:.1f}% of text), indicating font encoding issues."
        )
        deductions.append(reason)
        warnings.append("Some characters extracted as replacement or control symbols.")
        suggestions.append("Re-export your PDF using standard system fonts (Arial, Calibri, Inter, etc.).")

    # Check blank or near-empty pages among multi-page PDFs
    empty_pages = [idx + 1 for idx, txt in enumerate(page_texts) if len(txt.strip()) < 20]
    if page_count > 1 and empty_pages:
        deduction = min(6, 3 * len(empty_pages))
        score -= deduction
        page_list = ", ".join(str(p) for p in empty_pages)
        deductions.append(
            f"-{deduction} pts: Page(s) {page_list} yielded minimal or no selectable text."
        )
        warnings.append(f"Page(s) {page_list} have little or no extractable text.")
        suggestions.append("Remove trailing blank pages or verify non-empty pages use selectable text.")

    if word_count < 50:
        score -= 8
        deductions.append(
            f"-8 pts: Extracted text contains only {word_count} words; very sparse resumes risk incomplete ATS parsing."
        )
        warnings.append(f"Very low parseable text volume ({word_count} words).")
        suggestions.append("Ensure all resume sections use selectable text rather than embedded images.")

    if page_count > 3:
        score -= 2
        deductions.append(
            f"-2 pts: Resume spans {page_count} pages; most ATS screenings favor concise 1-3 page layouts."
        )
        suggestions.append("Consider tightening older details to fit within 1-2 pages where practical.")

    score = max(0, score)
    status = _status_for_points(score, MAX_READABILITY_SCORE)
    summary = (
        f"Verified {page_count} page(s), {word_count} selectable words, and clean character encoding."
        if not deductions
        else " ".join(deductions)
    )
    return (
        ATSCheckResult(
            name="PDF Readability & Text Extraction",
            status=status,
            score=score,
            max_score=MAX_READABILITY_SCORE,
            details=summary,
            deductions=tuple(deductions),
        ),
        warnings,
        suggestions,
    )


def _has_valid_phone(text: str) -> bool:
    for match in _PHONE_CANDIDATE_PATTERN.findall(text):
        digits = re.sub(r"\D", "", match)
        if 10 <= len(digits) <= 15:
            return True
    return False


def _evaluate_contact_info(
    combined_text: str, link_uris: list[str]
) -> tuple[ATSCheckResult, list[str], list[str]]:
    score = MAX_CONTACT_SCORE
    deductions: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []
    found_items: list[str] = []

    has_email = bool(_EMAIL_PATTERN.search(combined_text))
    if has_email:
        found_items.append("email")
    else:
        score -= 7
        deductions.append("-7 pts: No standard email address was detected in extracted text.")
        warnings.append("Missing or unparseable email address.")
        suggestions.append("Include a plain-text email address in the main contact header.")

    has_phone = _has_valid_phone(combined_text)
    if has_phone:
        found_items.append("phone number")
    else:
        score -= 5
        deductions.append("-5 pts: No standard phone number (10-15 digits) was detected.")
        warnings.append("Missing or non-standard phone number format.")
        suggestions.append("Add a clearly formatted phone number (e.g., +1-555-010-9999).")

    has_link_in_text = bool(_PROFILE_URL_PATTERN.search(combined_text))
    has_profile_uri = any(
        isinstance(uri, str) and uri.strip().lower().startswith(("http://", "https://"))
        for uri in link_uris
    )
    if has_link_in_text or has_profile_uri:
        found_items.append("profile/portfolio link")
    else:
        score -= 3
        deductions.append("-3 pts: No LinkedIn, GitHub, or portfolio URL was detected.")
        suggestions.append("Add a LinkedIn or GitHub profile URL in plain text or clickable hyperlink.")

    score = max(0, score)
    status = _status_for_points(score, MAX_CONTACT_SCORE)
    details = (
        f"Detected {', '.join(found_items)} cleanly."
        if not deductions
        else f"Detected: {', '.join(found_items) or 'none'}. " + " ".join(deductions)
    )
    return (
        ATSCheckResult(
            name="Contact Information",
            status=status,
            score=score,
            max_score=MAX_CONTACT_SCORE,
            details=details,
            deductions=tuple(deductions),
        ),
        warnings,
        suggestions,
    )


def _evaluate_sections(combined_text: str) -> tuple[ATSCheckResult, list[str], list[str]]:
    found_sections: set[str] = set()
    for raw_line in combined_text.splitlines():
        cleaned_line = re.sub(r"^[\s•\-*▪◦‣–]+|[:|\-]+$", "", raw_line.strip())
        if not cleaned_line or len(cleaned_line.split()) > 6:
            continue
        for section_key, (pattern, _pts) in _SECTION_PATTERNS.items():
            if pattern.match(cleaned_line):
                found_sections.add(section_key)

    score = MAX_SECTIONS_SCORE
    deductions: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    readable_names = {
        "experience": "Experience",
        "education": "Education",
        "skills": "Skills",
        "projects_or_summary": "Projects / Summary",
    }
    missing = [key for key in _SECTION_PATTERNS if key not in found_sections]
    for key in missing:
        pts = _SECTION_PATTERNS[key][1]
        score -= pts
        label = readable_names[key]
        deductions.append(f"-{pts} pts: Standard '{label}' heading was not detected.")
        warnings.append(f"Missing standard '{label}' section heading.")
        suggestions.append(f"Use a clear standard heading such as '{label}' so ATS parsers classify entries accurately.")

    score = max(0, score)
    status = _status_for_points(score, MAX_SECTIONS_SCORE)
    present_labels = [readable_names[k] for k in _SECTION_PATTERNS if k in found_sections]
    details = (
        f"Found standard headings: {', '.join(present_labels)}."
        if not deductions
        else f"Found: {', '.join(present_labels) or 'none'}. " + " ".join(deductions)
    )
    return (
        ATSCheckResult(
            name="Standard Section Headings",
            status=status,
            score=score,
            max_score=MAX_SECTIONS_SCORE,
            details=details,
            deductions=tuple(deductions),
        ),
        warnings,
        suggestions,
    )


def _detect_multicolumn_page(page: pymupdf.Page) -> bool:
    """Detect side-by-side multi-line body columns while ignoring single header/date lines."""
    page_width = float(page.rect.width or 612.0)
    if page_width <= 0:
        return False

    body_blocks: list[tuple[float, float, float, float, int]] = []
    for block in page.get_text("blocks"):
        if len(block) < 7 or block[6] != 0:
            continue
        x0, y0, x1, y1, raw_text = float(block[0]), float(block[1]), float(block[2]), float(block[3]), str(block[4])
        text = raw_text.strip()
        block_width = x1 - x0
        if len(text) < 15 or block_width >= 0.55 * page_width:
            continue
        line_count = len([ln for ln in text.splitlines() if ln.strip()])
        body_blocks.append((x0, y0, x1, y1, line_count))

    column_pairs = 0
    for idx, a in enumerate(body_blocks):
        ax0, ay0, ax1, ay1, a_lines = a
        ah = max(ay1 - ay0, 1.0)
        for bx0, by0, bx1, by1, b_lines in body_blocks[idx + 1 :]:
            bh = max(by1 - by0, 1.0)
            overlap_y = min(ay1, by1) - max(ay0, by0)
            if overlap_y <= 0.25 * min(ah, bh):
                continue
            horizontally_separate = bx0 > ax1 + 16 or ax0 > bx1 + 16
            # Require at least one block to span multiple lines (avoids matching right-aligned dates)
            if horizontally_separate and (a_lines >= 2 or b_lines >= 2):
                column_pairs += 1
                if column_pairs >= 2:
                    return True
    return False


def _detect_tables_on_page(page: pymupdf.Page) -> int:
    """Safely detect table grids on a PDF page."""
    if not hasattr(page, "find_tables"):
        return 0
    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", None)
        return len(tables) if tables else 0
    except Exception:
        return 0


def _image_dependency_on_page(page: pymupdf.Page, page_word_count: int) -> tuple[bool, bool]:
    """Return (has_any_image, seems_image_dependent).

    Never penalizes small decorative logos/icons when selectable text is healthy.
    """
    images = page.get_images(full=True)
    if not images:
        return False, False

    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    total_img_area = 0.0
    if hasattr(page, "get_image_info"):
        try:
            for info in page.get_image_info(xrefs=False):
                bbox = info.get("bbox")
                if bbox and len(bbox) == 4:
                    w = max(float(bbox[2]) - float(bbox[0]), 0.0)
                    h = max(float(bbox[3]) - float(bbox[1]), 0.0)
                    total_img_area += w * h
        except Exception:
            total_img_area = 0.0

    # Fall back to image block geometry if get_image_info had no bbox data
    if total_img_area == 0.0:
        for block in page.get_text("blocks"):
            if len(block) >= 7 and block[6] == 1:
                w = max(float(block[2]) - float(block[0]), 0.0)
                h = max(float(block[3]) - float(block[1]), 0.0)
                total_img_area += w * h

    img_ratio = total_img_area / page_area
    # Only flag when graphics dominate the page OR selectable text on the image page is sparse
    if page_word_count < 40 or img_ratio >= 0.25:
        return True, True
    return True, False


def _evaluate_layout(doc: pymupdf.Document, page_texts: list[str]) -> tuple[ATSCheckResult, list[str], list[str]]:
    score = MAX_LAYOUT_SCORE
    deductions: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []
    notes: list[str] = []

    multicolumn_pages: list[int] = []
    table_count_total = 0
    image_dependent_pages: list[int] = []
    benign_image_pages: list[int] = []
    fragmented_pages: list[int] = []

    for idx in range(doc.page_count):
        page = doc.load_page(idx)
        page_num = idx + 1
        page_words = len(page_texts[idx].split())

        if _detect_multicolumn_page(page):
            multicolumn_pages.append(page_num)

        table_count_total += _detect_tables_on_page(page)

        has_img, img_dependent = _image_dependency_on_page(page, page_words)
        if img_dependent:
            image_dependent_pages.append(page_num)
        elif has_img:
            benign_image_pages.append(page_num)

        text_blocks = [
            b for b in page.get_text("blocks")
            if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
        ]
        if len(text_blocks) >= 25:
            avg_words_per_block = page_words / len(text_blocks)
            if avg_words_per_block < 3.5:
                fragmented_pages.append(page_num)

    # Multi-column layout: report as potential ATS risk (moderate deduction, never automatic failure)
    if multicolumn_pages:
        score -= 6
        pages_str = ", ".join(str(p) for p in multicolumn_pages)
        deductions.append(
            f"-6 pts: Potential multi-column layout risk detected on page(s) {pages_str}; "
            "multi-column flow can be read out of order by older ATS parsers."
        )
        warnings.append(
            f"Multi-column layout detected on page(s) {pages_str} (potential ATS reading-order risk)."
        )
        suggestions.append(
            "Verify reading order in extracted text or consider a single-column layout for strict ATS portals."
        )

    if table_count_total > 0:
        score -= 6
        deductions.append(
            f"-6 pts: Detected {table_count_total} table structure(s); table cells can scramble text extraction."
        )
        warnings.append(f"PDF contains {table_count_total} table grid(s) that may disrupt ATS parsing.")
        suggestions.append("Replace layout tables with standard section blocks and aligned lines.")

    if image_dependent_pages:
        score -= 8
        pages_str = ", ".join(str(p) for p in image_dependent_pages)
        deductions.append(
            f"-8 pts: Page(s) {pages_str} contain large embedded graphic(s) or sparse selectable text "
            "alongside images, suggesting content may rely on non-selectable graphics."
        )
        warnings.append(f"Important resume details on page(s) {pages_str} may depend on embedded images.")
        suggestions.append("Convert image-embedded sections (charts, banners, or graphic text) into plain selectable text.")
    elif benign_image_pages:
        notes.append(
            "Embedded graphic(s) detected alongside complete selectable text (no deduction applied)."
        )

    if fragmented_pages:
        score -= 5
        pages_str = ", ".join(str(p) for p in fragmented_pages)
        deductions.append(
            f"-5 pts: Page(s) {pages_str} split text across many small disjoint blocks (<3.5 words/block), "
            "typical of positioned text boxes."
        )
        warnings.append(f"Fragmented text boxes detected on page(s) {pages_str}.")
        suggestions.append("Use flowing paragraphs and bullet lists instead of floating text boxes.")

    score = max(0, score)
    # Adjustment #2: a standalone multi-column layout risk must not fail the layout check outright
    has_only_multicolumn_risk = bool(multicolumn_pages) and not (
        table_count_total > 0 or image_dependent_pages or fragmented_pages
    )
    status = "warn" if has_only_multicolumn_risk else _status_for_points(score, MAX_LAYOUT_SCORE)

    if not deductions:
        base_detail = "Single-column, table-free text flow with no image-dependent barriers detected."
        details = f"{base_detail} {' '.join(notes)}".strip()
    else:
        details = " ".join(deductions + notes)

    return (
        ATSCheckResult(
            name="Layout & Parsing Complexity",
            status=status,
            score=score,
            max_score=MAX_LAYOUT_SCORE,
            details=details,
            deductions=tuple(deductions),
        ),
        warnings,
        suggestions,
    )


def _evaluate_content_structure(combined_text: str) -> tuple[ATSCheckResult, list[str], list[str]]:
    score = MAX_STRUCTURE_SCORE
    deductions: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    words = combined_text.split()
    word_count = len(words)
    lines = [ln.strip() for ln in combined_text.splitlines() if ln.strip()]
    line_count = len(lines)

    # 1. Word volume (up to 8 pts inside this 20-pt bucket)
    if word_count < 80:
        score -= 6
        deductions.append(
            f"-6 pts: Brief content ({word_count} words); insufficient structured details for full ATS parsing."
        )
        warnings.append(f"Resume has low word density ({word_count} words).")
        suggestions.append("Expand experience and project bullets with clear action verbs and tools.")
    elif word_count < 150 or word_count > 1500:
        score -= 3
        note = "short" if word_count < 150 else "lengthy"
        deductions.append(
            f"-3 pts: Resume length is {note} ({word_count} words; target ~150-1500 words)."
        )
        suggestions.append("Aim for balanced 150-1200 word density across key experience and skills.")

    # 2. Line structure / wall-of-text detection (up to 6 pts)
    long_lines = [ln for ln in lines if len(ln) > 260]
    if line_count < 10:
        score -= 6
        deductions.append(
            f"-6 pts: Only {line_count} formatted line(s) extracted; structure lacks clear visual separation."
        )
        warnings.append("Extracted content has too few line breaks.")
        suggestions.append("Break dense paragraphs into structured headings and scannable bullet points.")
    elif len(long_lines) > max(3, line_count // 3):
        score -= 3
        deductions.append(
            f"-3 pts: {len(long_lines)} overly long line(s) (>260 chars), indicating dense paragraph blocks."
        )
        suggestions.append("Split dense paragraphs into concise bullet points.")

    # 3. Bullet usage (up to 6 pts)
    bullet_lines = sum(1 for ln in lines if _BULLET_LINE_PATTERN.match(ln))
    if bullet_lines == 0:
        score -= 6
        deductions.append(
            "-6 pts: No standard bullet points ('-', '*', or '•') detected in extracted text."
        )
        warnings.append("No standard bullet formatting detected.")
        suggestions.append("Use standard bullet points under roles and projects for reliable ATS parsing.")
    elif bullet_lines < 3:
        score -= 3
        deductions.append(
            f"-3 pts: Only {bullet_lines} bulleted line(s) detected; use bullets consistently for achievements."
        )
        suggestions.append("Format role responsibilities and project highlights as consistent bullet points.")

    score = max(0, score)
    status = _status_for_points(score, MAX_STRUCTURE_SCORE)
    details = (
        f"Well-structured text ({word_count} words across {line_count} lines, {bullet_lines} bullet items)."
        if not deductions
        else " ".join(deductions)
    )
    return (
        ATSCheckResult(
            name="Content Structure & Readability",
            status=status,
            score=score,
            max_score=MAX_STRUCTURE_SCORE,
            details=details,
            deductions=tuple(deductions),
        ),
        warnings,
        suggestions,
    )


def evaluate_resume_ats(
    file_bytes: bytes,
    extracted_text: str | None = None,
) -> ATSEvaluationResult:
    """Evaluate a PDF resume's ATS parseability and formatting hygiene.

    Completely independent of any job description, Job Match Score, or Gemini AI call.

    Args:
        file_bytes: Raw bytes of the uploaded PDF resume.
        extracted_text: Optional pre-extracted normalized resume text.

    Returns:
        ATSEvaluationResult containing explainable overall score, individual check
        breakdowns, warnings, improvement suggestions, and explicit capability boundaries.

    Raises:
        ATSEvaluationError: If the PDF cannot be opened, is encrypted, or has no text.
    """
    if not file_bytes:
        raise ATSEvaluationError("Uploaded PDF bytes cannot be empty for ATS evaluation.")

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ATSEvaluationError(
            "Unable to inspect PDF layout for ATS evaluation. Ensure the file is a valid PDF."
        ) from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ATSEvaluationError(
                "Password-protected PDFs cannot be parsed cleanly by ATS systems or inspected locally."
            )
        if doc.page_count == 0:
            raise ATSEvaluationError("PDF contains zero pages.")

        page_texts: list[str] = []
        link_uris: list[str] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            page_texts.append(page.get_text("text") or "")
            try:
                for link in page.get_links():
                    uri = link.get("uri")
                    if isinstance(uri, str) and uri.strip():
                        link_uris.append(uri.strip())
            except Exception:
                continue

        combined_text = (
            extracted_text.strip()
            if isinstance(extracted_text, str) and extracted_text.strip()
            else "\n\n".join(txt.strip() for txt in page_texts if txt.strip()).strip()
        )

        readability_res, w1, s1 = _evaluate_readability(page_texts, combined_text)
        contact_res, w2, s2 = _evaluate_contact_info(combined_text, link_uris)
        section_res, w3, s3 = _evaluate_sections(combined_text)
        layout_res, w4, s4 = _evaluate_layout(doc, page_texts)
        structure_res, w5, s5 = _evaluate_content_structure(combined_text)
    finally:
        doc.close()

    checks = [readability_res, contact_res, section_res, layout_res, structure_res]
    total_points = sum(chk.score for chk in checks)
    ats_score = round((total_points / TOTAL_MAX_SCORE) * 100, 1)

    if ats_score >= 80.0:
        status_label = "ATS Friendly"
    elif ats_score >= 55.0:
        status_label = "Needs Minor Fixes"
    else:
        status_label = "ATS Risk"

    warnings = list(dict.fromkeys([*w1, *w2, *w3, *w4, *w5]))
    suggestions = list(dict.fromkeys([*s1, *s2, *s3, *s4, *s5]))

    return ATSEvaluationResult(
        ats_score=ats_score,
        status_label=status_label,
        checks=checks,
        warnings=warnings,
        suggestions=suggestions,
    )
