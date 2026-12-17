"""Streamlit SaaS dashboard for the AI Resume Analyzer application."""

from __future__ import annotations

import hashlib
import html
import importlib
from typing import Any

import streamlit as st

import job_matcher

# Refresh cached module if Streamlit hot-reloads app.py before job_matcher reloads.
if not hasattr(job_matcher, "GeminiRateLimitError"):
    importlib.reload(job_matcher)

from ats_evaluator import ATSEvaluationError, ATSEvaluationResult, evaluate_resume_ats
from job_matcher import (
    DEFAULT_SCORING_WEIGHTS,
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL,
    GeminiAPIError,
    GeminiAnalysisResult,
    GeminiConfigError,
    GeminiRateLimitError,
    GeminiValidationError,
    JobMatchError,
    MatchResult,
    analyze_resume_against_job,
    analyze_resume_with_gemini,
)
from resume_parser import ParsedResume, ResumeParsingError, extract_text_from_pdf

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
_ANALYSIS_STATE_KEY = "resume_checker_results"
_ANALYSIS_CACHE_KEY = "resume_checker_analysis_cache"
_MAX_CACHED_ANALYSES = 10
_UPLOADER_VERSION_KEY = "_uploader_version"
_THEME_STATE_KEY = "rc_theme_mode"
_THEME_TOGGLE_KEY = "_theme_mode_toggle"
_NAV_OPTIONS = (
    "Dashboard",
    "Resume Analysis",
    "Interview Preparation",
    "About",
)


def _get_theme_tokens(theme: str) -> dict[str, str]:
    """Return coordinated Light or Dark mode design tokens."""
    if theme == "dark":
        return {
            "bg": "#0F172A",
            "sidebar_bg": "#0F172A",
            "card_bg": "#1E293B",
            "input_bg": "#1E293B",
            "input_text": "#FFFFFF",
            "placeholder": "#94A3B8",
            "code_bg": "#0F172A",
            "code_fg": "#F8FAFC",
            "hover_bg": "#334155",
            "text": "#F8FAFC",
            "muted": "#CBD5E1",
            "border": "#475569",
            "input_border": "#475569",
            "shadow": "0 4px 12px rgba(2, 6, 23, 0.45)",
            # Top 4 distinct card surfaces (dark coordinated)
            "match_bg": "linear-gradient(135deg, #1E293B 0%, #172554 100%)",
            "match_border": "#3B82F6",
            "match_pct": "#93C5FD",
            "ring_track": "#1E3A8A",
            "ring_text": "#F8FAFC",
            "ats_bg": "linear-gradient(180deg, #1E293B 0%, #2E1065 100%)",
            "ats_border": "#7C3AED",
            "ats_val": "#DDD6FE",
            "miss_bg": "linear-gradient(180deg, #1E293B 0%, #451A03 100%)",
            "miss_border": "#F59E0B",
            "ai_bg": "linear-gradient(180deg, #1E293B 0%, #134E4A 100%)",
            "ai_border": "#0D9488",
            # Section tints (dark coordinated)
            "sec_green_bg": "#072617",
            "sec_green_border": "#16A34A",
            "sec_orange_bg": "#2B1805",
            "sec_orange_border": "#F59E0B",
            "sec_blue_bg": "#101E3E",
            "sec_blue_border": "#2563EB",
            "sec_teal_bg": "#082927",
            "sec_teal_border": "#0D9488",
            "sec_purple_bg": "#1E123B",
            "sec_purple_border": "#7C3AED",
            # Pills
            "pill_blue_bg": "#1E3A8A",
            "pill_blue_fg": "#DBEAFE",
            "pill_blue_bd": "#3B82F6",
            "pill_green_bg": "#14532D",
            "pill_green_fg": "#DCFCE7",
            "pill_green_bd": "#22C55E",
            "pill_orange_bg": "#451A03",
            "pill_orange_fg": "#FEF3C7",
            "pill_orange_bd": "#F59E0B",
            "pill_purple_bg": "#3B0764",
            "pill_purple_fg": "#EDE9FE",
            "pill_purple_bd": "#8B5CF6",
            "upload_bg": "#1E293B",
            "upload_border": "#64748B",
            "upload_btn_bg": "#2563EB",
            "upload_btn_fg": "#FFFFFF",
            "upload_btn_hover": "#3B82F6",
            "upload_btn_border": "#2563EB",
            "upload_chip_bg": "#0F172A",
            "upload_icon_bg": "#2563EB",
            "upload_icon_fg": "#FFFFFF",
            "upload_hint_bg": "#1E293B",
            "upload_ok_bg": "#052E16",
            "upload_ok_fg": "#DCFCE7",
            "upload_ok_bd": "#16A34A",
        }

    return {
        "bg": "#F3F6FC",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "input_text": "#0F172A",
        "placeholder": "#64748B",
        "code_bg": "#F1F5F9",
        "code_fg": "#0F172A",
        "hover_bg": "#EFF6FF",
        "text": "#0F172A",
        "muted": "#64748B",
        "border": "#E2E8F0",
        "input_border": "#CBD5E1",
        "shadow": "0 2px 6px rgba(15, 23, 42, 0.05)",
        # Top 4 distinct card surfaces (light tinted)
        "match_bg": "linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%)",
        "match_border": "#93C5FD",
        "match_pct": "#1E3A8A",
        "ring_track": "#DBEAFE",
        "ring_text": "#0F172A",
        "ats_bg": "linear-gradient(180deg, #FFFFFF 0%, #F5F3FF 100%)",
        "ats_border": "#DDD6FE",
        "ats_val": "#5B21B6",
        "miss_bg": "linear-gradient(180deg, #FFFFFF 0%, #FFFBEB 100%)",
        "miss_border": "#FDE68A",
        "ai_bg": "linear-gradient(180deg, #FFFFFF 0%, #F0FDFA 100%)",
        "ai_border": "#99F6E4",
        # Section tints (light coordinated)
        "sec_green_bg": "#F0FDF4",
        "sec_green_border": "#BBF7D0",
        "sec_orange_bg": "#FFFBEB",
        "sec_orange_border": "#FDE68A",
        "sec_blue_bg": "#EFF6FF",
        "sec_blue_border": "#BFDBFE",
        "sec_teal_bg": "#F0FDFA",
        "sec_teal_border": "#99F6E4",
        "sec_purple_bg": "#F5F3FF",
        "sec_purple_border": "#DDD6FE",
        # Pills
        "pill_blue_bg": "#EFF6FF",
        "pill_blue_fg": "#1D4ED8",
        "pill_blue_bd": "#BFDBFE",
        "pill_green_bg": "#F0FDF4",
        "pill_green_fg": "#15803D",
        "pill_green_bd": "#BBF7D0",
        "pill_orange_bg": "#FFFBEB",
        "pill_orange_fg": "#B45309",
        "pill_orange_bd": "#FDE68A",
        "pill_purple_bg": "#F5F3FF",
        "pill_purple_fg": "#6D28D9",
        "pill_purple_bd": "#DDD6FE",
        "upload_bg": "#FFFFFF",
        "upload_border": "#CBD5E1",
        "upload_btn_bg": "#FFFFFF",
        "upload_btn_fg": "#0F172A",
        "upload_btn_hover": "#EFF6FF",
        "upload_btn_border": "#CBD5E1",
        "upload_chip_bg": "#F8FAFC",
        "upload_icon_bg": "#EFF6FF",
        "upload_icon_fg": "#2563EB",
        "upload_hint_bg": "#F8FAFC",
        "upload_ok_bg": "#F0FDF4",
        "upload_ok_fg": "#166534",
        "upload_ok_bd": "#BBF7D0",
    }


def _build_theme_css(theme: str) -> str:
    """Build full responsive Light/Dark SaaS stylesheet."""
    t = _get_theme_tokens(theme)
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --ats-bg: {t["bg"]};
    --ats-sidebar: {t["sidebar_bg"]};
    --ats-card: {t["card_bg"]};
    --ats-input-bg: {t["input_bg"]};
    --ats-input-text: {t["input_text"]};
    --ats-placeholder: {t["placeholder"]};
    --ats-code-bg: {t["code_bg"]};
    --ats-code-fg: {t["code_fg"]};
    --ats-hover-bg: {t["hover_bg"]};
    --ats-blue: #2563EB;
    --ats-purple: #7C3AED;
    --ats-teal: #0D9488;
    --ats-green: #16A34A;
    --ats-orange: #F59E0B;
    --ats-text: {t["text"]};
    --ats-muted: {t["muted"]};
    --ats-border: {t["border"]};
    --ats-input-border: {t["input_border"]};
    --ats-upload-bg: {t["upload_bg"]};
    --ats-upload-border: {t["upload_border"]};
    --ats-upload-btn-bg: {t["upload_btn_bg"]};
    --ats-upload-btn-fg: {t["upload_btn_fg"]};
    --ats-upload-btn-hover: {t["upload_btn_hover"]};
    --ats-upload-btn-border: {t["upload_btn_border"]};
    --ats-upload-chip-bg: {t["upload_chip_bg"]};
    --ats-upload-icon-bg: {t["upload_icon_bg"]};
    --ats-upload-icon-fg: {t["upload_icon_fg"]};
    --ats-shadow: {t["shadow"]};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: var(--ats-text);
    transition: background-color 0.2s ease, color 0.2s ease;
}}

.stApp,
div[data-testid="stAppViewContainer"],
div[data-testid="stMain"] {{
    background-color: var(--ats-bg) !important;
    color: var(--ats-text) !important;
}}

header[data-testid="stHeader"] {{
    background-color: transparent !important;
}}

/* Scrollbar styling for Light & Dark modes */
::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}
::-webkit-scrollbar-track {{
    background: var(--ats-bg);
}}
::-webkit-scrollbar-thumb {{
    background: var(--ats-input-border);
    border-radius: 999px;
}}

/* Sidebar & all inner sidebar containers */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
div[data-testid="stSidebarContent"],
div[data-testid="stSidebarUserContent"],
div[data-testid="stSidebarHeader"] {{
    background-color: var(--ats-sidebar) !important;
    color: var(--ats-text) !important;
}}

section[data-testid="stSidebar"] {{
    border-right: 1px solid var(--ats-border) !important;
}}

section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"],
section[data-testid="stSidebar"] div[data-testid="stAlert"],
section[data-testid="stSidebar"] div[data-testid="stAlertContainer"],
section[data-testid="stSidebar"] div[role="alert"] {{
    background-color: var(--ats-card) !important;
    border-color: var(--ats-border) !important;
    color: var(--ats-text) !important;
}}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] li {{
    color: var(--ats-text) !important;
}}

section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {{
    color: var(--ats-muted) !important;
}}

.block-container {{
    max-width: 1220px;
    padding-top: 3.75rem;
    padding-bottom: 2.5rem;
}}

h1, h2, h3, h4, h5, p, label, span, li {{
    color: var(--ats-text);
}}

div[data-testid="stCaptionContainer"] p,
div[data-testid="stWidgetLabel"] small {{
    color: var(--ats-muted) !important;
}}

hr {{
    border-color: var(--ats-border) !important;
}}

/* Inputs, textareas, selectboxes, dropdowns, and placeholders */
input, textarea,
div[data-baseweb="base-input"],
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"],
div[data-baseweb="textarea"] > div,
div[data-testid="stTextInputRootElement"],
div[data-testid="stTextAreaRootElement"],
div[data-testid="stNumberInputContainer"],
div[data-baseweb="select"] > div {{
    background-color: var(--ats-input-bg) !important;
    color: var(--ats-input-text) !important;
    border-color: var(--ats-input-border) !important;
    border-radius: 10px !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="select"] svg {{
    color: var(--ats-input-text) !important;
    fill: var(--ats-muted) !important;
}}

div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[data-baseweb="menu"],
ul[role="listbox"] {{
    background-color: var(--ats-card) !important;
    color: var(--ats-input-text) !important;
    border: 1px solid var(--ats-input-border) !important;
}}

li[role="option"],
ul[data-baseweb="menu"] li {{
    background-color: transparent !important;
    color: var(--ats-input-text) !important;
}}

li[role="option"]:hover,
li[aria-selected="true"],
ul[data-baseweb="menu"] li:hover {{
    background-color: var(--ats-hover-bg) !important;
    color: var(--ats-input-text) !important;
}}

textarea::placeholder,
input::placeholder {{
    color: var(--ats-placeholder) !important;
    opacity: 1 !important;
}}

input:disabled,
textarea:disabled {{
    color: var(--ats-muted) !important;
    -webkit-text-fill-color: var(--ats-muted) !important;
}}

/* Radio buttons, checkboxes, and sliders */
div[data-testid="stRadio"] label,
div[data-testid="stRadio"] p,
div[data-testid="stCheckbox"] label,
div[data-testid="stCheckbox"] p,
div[data-testid="stSlider"] label,
div[data-testid="stSlider"] p,
div[data-testid="stThumbValue"],
div[data-testid="stTickBar"] * {{
    color: var(--ats-text) !important;
}}

div[data-baseweb="radio"] > div:first-child,
span[data-baseweb="checkbox"] {{
    background-color: var(--ats-input-bg) !important;
    border-color: var(--ats-input-border) !important;
}}

div[data-testid="stSlider"] div[role="slider"] {{
    background-color: var(--ats-blue) !important;
    border-color: #93C5FD !important;
}}

/* File uploader, dropzone, browse button & uploaded file chip */
div[data-testid="stFileUploader"] {{
    background-color: transparent !important;
    color: var(--ats-text) !important;
}}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] label p {{
    color: var(--ats-text) !important;
}}

section[data-testid="stFileUploaderDropzone"],
div[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--ats-upload-bg) !important;
    border: 1px dashed var(--ats-upload-border) !important;
    border-radius: 10px !important;
    color: var(--ats-text) !important;
}}

section[data-testid="stFileUploaderDropzone"] *,
div[data-testid="stFileUploaderDropzone"] * {{
    color: var(--ats-text) !important;
}}

section[data-testid="stFileUploaderDropzone"] svg,
div[data-testid="stFileUploaderDropzone"] svg,
section[data-testid="stFileUploaderDropzone"] path,
div[data-testid="stFileUploaderDropzone"] path {{
    color: var(--ats-muted) !important;
    fill: currentColor !important;
    stroke: currentColor !important;
}}

section[data-testid="stFileUploaderDropzone"] div[data-testid="stFileUploaderDropzoneInstructions"],
section[data-testid="stFileUploaderDropzone"] div[data-testid="stFileUploaderDropzoneInstructions"] *,
div[data-testid="stFileUploaderDropzone"] div[data-testid="stFileUploaderDropzoneInstructions"],
div[data-testid="stFileUploaderDropzone"] div[data-testid="stFileUploaderDropzoneInstructions"] *,
section[data-testid="stFileUploaderDropzone"] small,
div[data-testid="stFileUploaderDropzone"] small {{
    background-color: transparent !important;
    color: var(--ats-muted) !important;
}}

section[data-testid="stFileUploaderDropzone"] button,
div[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--ats-upload-btn-bg) !important;
    color: var(--ats-upload-btn-fg) !important;
    border: 1px solid var(--ats-upload-btn-border) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}

section[data-testid="stFileUploaderDropzone"] button *,
div[data-testid="stFileUploaderDropzone"] button * {{
    color: var(--ats-upload-btn-fg) !important;
}}

section[data-testid="stFileUploaderDropzone"] button svg,
div[data-testid="stFileUploaderDropzone"] button svg,
section[data-testid="stFileUploaderDropzone"] button path,
div[data-testid="stFileUploaderDropzone"] button path {{
    color: var(--ats-upload-btn-fg) !important;
    fill: currentColor !important;
    stroke: currentColor !important;
}}

section[data-testid="stFileUploaderDropzone"] button:hover,
div[data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: var(--ats-upload-btn-hover) !important;
    border-color: var(--ats-upload-btn-hover) !important;
    color: var(--ats-upload-btn-fg) !important;
}}

/* Uploaded file chip (Streamlit 1.55+ stFileChips/stFileChip & legacy stFileUploaderFile) */
div[data-testid="stFileChips"] {{
    background-color: transparent !important;
    width: 100%;
}}

div[data-testid="stFileChip"],
div[data-testid="stFileUploaderFile"] {{
    background-color: var(--ats-upload-chip-bg) !important;
    color: var(--ats-text) !important;
    border: 1px solid var(--ats-input-border) !important;
    border-radius: 8px !important;
    padding: 0.4rem 0.65rem !important;
}}

div[data-testid="stFileChip"] > div:first-child {{
    background-color: var(--ats-upload-icon-bg) !important;
    color: var(--ats-upload-icon-fg) !important;
}}

div[data-testid="stFileChip"] > div:first-child svg,
div[data-testid="stFileChip"] > div:first-child path {{
    color: var(--ats-upload-icon-fg) !important;
    fill: currentColor !important;
}}

div[data-testid="stFileChipName"],
div[data-testid="stFileChipName"] *,
div[data-testid="stFileUploaderFileName"],
div[data-testid="stFileUploaderFile"] * {{
    color: var(--ats-text) !important;
}}

div[data-testid="stFileChip"] > div:nth-child(2) > div:last-child,
div[data-testid="stFileChip"] small,
div[data-testid="stFileUploaderFile"] small {{
    color: var(--ats-muted) !important;
}}

small[data-testid="stFileChipDeleteBtn"] button,
div[data-testid="stFileUploaderDeleteBtn"] button {{
    background-color: transparent !important;
    border: none !important;
    color: var(--ats-muted) !important;
}}

small[data-testid="stFileChipDeleteBtn"] button *,
small[data-testid="stFileChipDeleteBtn"] button svg,
small[data-testid="stFileChipDeleteBtn"] button path,
div[data-testid="stFileUploaderDeleteBtn"] button *,
div[data-testid="stFileUploaderDeleteBtn"] button svg,
div[data-testid="stFileUploaderDeleteBtn"] button path {{
    color: var(--ats-muted) !important;
    fill: currentColor !important;
}}

small[data-testid="stFileChipDeleteBtn"] button:hover,
small[data-testid="stFileChipDeleteBtn"] button:hover *,
small[data-testid="stFileChipDeleteBtn"] button:hover svg,
div[data-testid="stFileUploaderDeleteBtn"] button:hover,
div[data-testid="stFileUploaderDeleteBtn"] button:hover * {{
    background-color: transparent !important;
    color: var(--ats-text) !important;
}}

/* Expanders & st.status containers */
div[data-testid="stExpander"],
div[data-testid="stExpander"] > details,
div[data-testid="stExpanderDetails"],
div[data-testid="stStatusWidget"] {{
    background-color: var(--ats-card) !important;
    border-color: var(--ats-border) !important;
    color: var(--ats-text) !important;
    border-radius: 12px !important;
}}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary * {{
    color: var(--ats-text) !important;
}}

/* Code & pre blocks */
pre, code, div[data-testid="stCode"], div[data-testid="stCode"] pre {{
    background-color: var(--ats-code-bg) !important;
    color: var(--ats-code-fg) !important;
    border-radius: 6px;
}}

code {{
    padding: 0.12rem 0.38rem;
    border: 1px solid var(--ats-border);
}}

pre code {{
    border: none;
    padding: 0;
}}

div[data-testid="stMetric"] {{
    background-color: var(--ats-card) !important;
    border: 1px solid var(--ats-border) !important;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    box-shadow: var(--ats-shadow);
}}

div[data-testid="stMetricLabel"] p {{
    color: var(--ats-muted) !important;
    font-weight: 600 !important;
}}

div[data-testid="stMetricValue"] {{
    color: var(--ats-text) !important;
}}

/* Alerts (info, success, warning, error) including inner stAlertContainer */
div[data-testid="stAlert"],
div[data-testid="stAlertContainer"],
div[role="alert"] {{
    background-color: var(--ats-card) !important;
    border: 1px solid var(--ats-border) !important;
    border-radius: 10px !important;
    color: var(--ats-text) !important;
}}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] li,
div[data-testid="stAlert"] strong,
div[data-testid="stAlert"] span {{
    color: var(--ats-text) !important;
}}

div[data-testid="stAlert"] code {{
    background-color: var(--ats-code-bg) !important;
    color: var(--ats-code-fg) !important;
    border: 1px solid var(--ats-border) !important;
}}

/* Rounded SaaS card containers */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--ats-card) !important;
    border: 1px solid var(--ats-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--ats-shadow);
    padding: 0.25rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}

/* Hero-banner header with blue-to-purple gradient */
.ats-hero {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    background: linear-gradient(120deg, #1D4ED8 0%, #2563EB 45%, #7C3AED 100%);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.18);
}}
.ats-hero-left {{
    display: flex;
    align-items: center;
    gap: 0.95rem;
}}
.ats-logo-mark {{
    width: 44px;
    height: 44px;
    border-radius: 11px;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.35);
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.03em;
    flex-shrink: 0;
}}
.ats-hero-title {{
    font-size: 1.55rem;
    font-weight: 700;
    color: #FFFFFF !important;
    margin: 0 0 0.25rem 0;
    line-height: 1.2;
}}
.ats-hero-sub {{
    font-size: 0.92rem;
    color: rgba(255, 255, 255, 0.9) !important;
    margin: 0;
    line-height: 1.45;
}}
.ats-hero-badge {{
    font-size: 0.76rem;
    font-weight: 600;
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.32);
    padding: 0.32rem 0.78rem;
    border-radius: 999px;
    white-space: nowrap;
}}

/* Sidebar brand */
.rc-brand {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0 0.5rem 0;
}}
.rc-brand-icon {{
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: linear-gradient(135deg, #2563EB, #7C3AED);
    color: #FFFFFF !important;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
    flex-shrink: 0;
}}
.rc-brand-name {{
    font-size: 1rem;
    font-weight: 700;
    color: var(--ats-text);
    line-height: 1.2;
}}
.rc-brand-tag {{
    font-size: 0.75rem;
    color: var(--ats-muted);
}}

/* Top-right theme toggle bar & alignment */
.st-key-{_THEME_TOGGLE_KEY} {{
    display: flex;
    justify-content: flex-end;
    align-items: center;
    padding: 0.25rem 0.4rem;
}}
.st-key-{_THEME_TOGGLE_KEY} label {{
    background-color: var(--ats-card);
    border: 1px solid var(--ats-border);
    border-radius: 999px;
    padding: 0.35rem 0.85rem;
    box-shadow: var(--ats-shadow);
    font-weight: 600;
    font-size: 0.85rem;
    color: var(--ats-text) !important;
}}

/* Top 4 Analytics Cards - Responsive CSS Grid with container-aware breakpoints */
.ats-kpi-shell {{
    container-type: inline-size;
    container-name: kpi-shell;
    width: 100%;
    box-sizing: border-box;
    margin-bottom: 0.85rem;
}}
.ats-kpi-grid {{
    display: grid;
    grid-template-columns: minmax(360px, 1.65fr) repeat(3, minmax(185px, 1fr));
    gap: 0.9rem;
    width: 100%;
    box-sizing: border-box;
    align-items: stretch;
}}
.ats-kpi-grid *,
.ats-dim-grid *,
.ats-section-box,
.ats-section-box *,
.ats-hero,
.ats-hero * {{
    box-sizing: border-box;
}}
.ats-stat-card {{
    box-sizing: border-box;
    width: 100%;
    min-width: 0;
    height: 100%;
    min-height: 186px;
    border-radius: 12px;
    padding: 1rem 1.05rem;
    border: 1px solid var(--ats-border);
    box-shadow: var(--ats-shadow);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.55rem;
    overflow: hidden;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.ats-card-match {{
    background: {t["match_bg"]};
    border: 1.5px solid {t["match_border"]};
    border-left: 5px solid #2563EB;
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-start;
    gap: 1rem;
}}
.ats-card-purple {{
    background: {t["ats_bg"]};
    border-color: {t["ats_border"]};
    border-top: 3px solid #7C3AED;
}}
.ats-card-orange {{
    background: {t["miss_bg"]};
    border-color: {t["miss_border"]};
    border-top: 3px solid #F59E0B;
}}
.ats-card-teal {{
    background: {t["ai_bg"]};
    border-color: {t["ai_border"]};
    border-top: 3px solid #0D9488;
}}
.ats-stat-card > div {{
    min-width: 0;
    max-width: 100%;
}}
.ats-stat-label {{
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ats-muted);
    margin-bottom: 0.35rem;
    overflow-wrap: break-word;
    word-break: break-word;
}}
.ats-stat-value {{
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--ats-text);
    line-height: 1.15;
    margin-bottom: 0.25rem;
    overflow-wrap: break-word;
}}
.ats-stat-value-muted {{
    font-size: 1.2rem;
    font-weight: 600;
    color: {t["ats_val"]};
    line-height: 1.25;
    margin-bottom: 0.25rem;
    overflow-wrap: break-word;
}}
.ats-stat-sub {{
    font-size: 0.8rem;
    color: var(--ats-muted);
    line-height: 1.4;
    overflow-wrap: break-word;
    word-break: break-word;
}}
.ats-score-ring-wrap {{
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    max-width: 100%;
}}
.ats-score-ring {{
    display: block;
    width: 136px;
    height: 136px;
    max-width: 100%;
    flex-shrink: 0;
}}
.ats-match-meta {{
    flex: 1 1 150px;
    min-width: 0;
    max-width: 100%;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}}
.ats-match-big {{
    font-size: 1.9rem;
    font-weight: 700;
    color: {t["match_pct"]};
    line-height: 1.05;
    overflow-wrap: break-word;
}}

@container kpi-shell (max-width: 1040px) {{
    .ats-kpi-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}
@container kpi-shell (max-width: 580px) {{
    .ats-kpi-grid {{
        grid-template-columns: minmax(0, 1fr);
    }}
}}
@container kpi-shell (max-width: 420px) {{
    .ats-card-match {{
        flex-direction: column;
        align-items: flex-start;
    }}
    .ats-match-meta {{
        flex: 1 1 auto;
        width: 100%;
    }}
}}

/* Dimension breakdown & evidence cards - Responsive CSS Grid */
.ats-dim-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
    gap: 0.85rem;
    width: 100%;
    box-sizing: border-box;
    align-items: stretch;
    margin-bottom: 0.65rem;
}}
.ats-dim-card {{
    box-sizing: border-box;
    width: 100%;
    min-width: 0;
    height: 100%;
    background-color: var(--ats-card);
    border: 1px solid var(--ats-border);
    border-radius: 11px;
    padding: 0.85rem 1rem;
    box-shadow: var(--ats-shadow);
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    overflow: hidden;
}}
.ats-dim-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    min-width: 0;
    margin-bottom: 0.45rem;
}}
.ats-dim-title-wrap {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
    min-width: 0;
    flex: 1 1 auto;
}}
.ats-dim-title {{
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--ats-text);
    overflow-wrap: break-word;
}}
.ats-dim-weight {{
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--ats-muted);
    background-color: var(--ats-hover-bg);
    border: 1px solid var(--ats-border);
    padding: 0.12rem 0.48rem;
    border-radius: 999px;
    white-space: nowrap;
}}
.ats-dim-score {{
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ats-text);
    flex-shrink: 0;
}}
.ats-dim-bar-track {{
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background-color: var(--ats-border);
    overflow: hidden;
    margin-bottom: 0.5rem;
}}
.ats-dim-bar-fill {{
    height: 100%;
    border-radius: 999px;
}}
.ats-dim-why {{
    font-size: 0.82rem;
    color: var(--ats-muted);
    line-height: 1.45;
    margin: 0;
    overflow-wrap: break-word;
    word-break: break-word;
}}

/* Coordinated Dashboard Analysis Sections */
.ats-section-box {{
    box-sizing: border-box;
    width: 100%;
    min-width: 0;
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    border: 1px solid var(--ats-border);
    box-shadow: var(--ats-shadow);
    margin-bottom: 0.65rem;
    overflow-wrap: break-word;
}}
.ats-sec-green {{
    background-color: {t["sec_green_bg"]};
    border-color: {t["sec_green_border"]};
    border-left: 4px solid #16A34A;
}}
.ats-sec-orange {{
    background-color: {t["sec_orange_bg"]};
    border-color: {t["sec_orange_border"]};
    border-left: 4px solid #F59E0B;
}}
.ats-sec-blue {{
    background-color: {t["sec_blue_bg"]};
    border-color: {t["sec_blue_border"]};
    border-left: 4px solid #2563EB;
}}
.ats-sec-teal {{
    background-color: {t["sec_teal_bg"]};
    border-color: {t["sec_teal_border"]};
    border-left: 4px solid #0D9488;
}}
.ats-sec-purple {{
    background-color: {t["sec_purple_bg"]};
    border-color: {t["sec_purple_border"]};
    border-left: 4px solid #7C3AED;
}}
.ats-sec-title {{
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--ats-text);
    margin: 0 0 0.55rem 0;
}}
.ats-sec-list {{
    margin: 0;
    padding-left: 1.15rem;
    color: var(--ats-text);
    font-size: 0.9rem;
    line-height: 1.55;
}}
.ats-sec-list li {{
    margin-bottom: 0.35rem;
    color: var(--ats-text);
}}
.ats-sec-empty {{
    font-size: 0.86rem;
    color: var(--ats-muted);
    margin: 0;
}}

/* Skill & status pills */
.rc-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
    margin-top: 0.35rem;
}}
.rc-pill {{
    display: inline-block;
    box-sizing: border-box;
    max-width: 100%;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 500;
    line-height: 1.3;
    border: 1px solid transparent;
    overflow-wrap: break-word;
    white-space: normal;
}}
.rc-pill-blue {{
    background-color: {t["pill_blue_bg"]};
    color: {t["pill_blue_fg"]};
    border-color: {t["pill_blue_bd"]};
}}
.rc-pill-green {{
    background-color: {t["pill_green_bg"]};
    color: {t["pill_green_fg"]};
    border-color: {t["pill_green_bd"]};
}}
.rc-pill-orange {{
    background-color: {t["pill_orange_bg"]};
    color: {t["pill_orange_fg"]};
    border-color: {t["pill_orange_bd"]};
}}
.rc-pill-purple {{
    background-color: {t["pill_purple_bg"]};
    color: {t["pill_purple_fg"]};
    border-color: {t["pill_purple_bd"]};
}}

.rc-upload-hint {{
    background-color: {t["upload_hint_bg"]};
    border: 1px dashed var(--ats-input-border);
    border-radius: 8px;
    padding: 0.45rem 0.7rem;
    font-size: 0.8rem;
    color: var(--ats-muted);
    margin-bottom: 0.5rem;
}}
.rc-upload-ok {{
    background-color: {t["upload_ok_bg"]};
    border: 1px solid {t["upload_ok_bd"]};
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    color: {t["upload_ok_fg"]};
    font-size: 0.84rem;
    margin-top: 0.45rem;
}}

/* Buttons */
div.stButton > button[kind="primary"] {{
    background: linear-gradient(90deg, #2563EB 0%, #7C3AED 100%);
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.25rem;
    font-weight: 600;
    font-size: 0.96rem;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.25);
}}
div.stButton > button[kind="primary"]:hover {{
    background: linear-gradient(90deg, #1D4ED8 0%, #6D28D9 100%);
}}
div.stButton > button[kind="secondary"] {{
    background-color: var(--ats-card) !important;
    color: var(--ats-text) !important;
    border: 1px solid var(--ats-input-border) !important;
    border-radius: 8px !important;
}}

@media (max-width: 1024px) {{
    .ats-kpi-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 768px) {{
    .block-container {{
        padding-top: 3.5rem;
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }}
    .ats-hero, .ats-card-match {{
        flex-direction: column;
        align-items: flex-start;
    }}
    .ats-match-meta {{
        flex: 1 1 auto;
        width: 100%;
    }}
    .ats-kpi-grid {{
        grid-template-columns: minmax(0, 1fr);
    }}
    .ats-hero-title {{
        font-size: 1.32rem;
    }}
    .ats-stat-card {{
        min-height: auto;
    }}
    .st-key-{_THEME_TOGGLE_KEY} {{
        justify-content: flex-end;
    }}
}}
</style>
"""


def _render_theme_toggle() -> str:
    """Render the top-right Light/Dark mode toggle and persist state across reruns."""
    if _THEME_STATE_KEY not in st.session_state:
        st.session_state[_THEME_STATE_KEY] = "light"

    prev_theme = st.session_state[_THEME_STATE_KEY]
    if prev_theme not in ("light", "dark"):
        prev_theme = "light"
    is_dark = prev_theme == "dark"

    _, toggle_col = st.columns([5.0, 2.0], vertical_alignment="center")
    with toggle_col:
        toggled = st.toggle(
            "☀️ / 🌙 Dark Mode",
            value=is_dark,
            key=_THEME_TOGGLE_KEY,
        )

    if isinstance(toggled, bool):
        new_theme = "dark" if toggled else "light"
        st.session_state[_THEME_STATE_KEY] = new_theme
        if new_theme != prev_theme:
            st.rerun()
        return new_theme

    return prev_theme


def _inject_styles(theme: str = "light") -> None:
    """Apply the Light or Dark SaaS ATS dashboard stylesheet."""
    st.markdown(_build_theme_css(theme), unsafe_allow_html=True)


def _render_sidebar() -> str:
    """Render sidebar brand, navigation, and session status; return active section."""
    with st.sidebar:
        st.markdown(
            """
            <div class="rc-brand">
                <div class="rc-brand-icon">ATS</div>
                <div>
                    <div class="rc-brand-name">AI Resume Analyzer</div>
                    <div class="rc-brand-tag">Candidate Screening Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("NAVIGATION")
        selected = st.radio(
            "Workspace section",
            options=list(_NAV_OPTIONS),
            label_visibility="collapsed",
        )
        active_page = selected if selected in _NAV_OPTIONS else "Dashboard"

        st.divider()
        has_results = st.session_state.get(_ANALYSIS_STATE_KEY) is not None
        if has_results:
            st.success("Analysis ready in session")
        else:
            st.caption("Upload a PDF resume and paste a job description to begin.")

        st.info(
            f"**Screening Models**\n\n"
            f"- Primary: `{GEMINI_MODEL}`\n"
            f"- Fallback: `{GEMINI_FALLBACK_MODEL}`\n\n"
            "Keyword match % measures literal word overlap—not hiring probability."
        )

    return active_page


def _render_hero_banner(title: str, subtitle: str) -> None:
    """Render a polished blue-to-purple gradient hero banner with white readable text."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="ats-hero">
            <div class="ats-hero-left">
                <div class="ats-logo-mark">AI</div>
                <div>
                    <h1 class="ats-hero-title">{safe_title}</h1>
                    <p class="ats-hero-sub">{safe_subtitle}</p>
                </div>
            </div>
            <span class="ats-hero-badge">ATS · Gemini AI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pills(items: list[str], variant: str, empty_message: str) -> None:
    """Render escaped skill or keyword items as compact pill badges."""
    if not items:
        st.info(empty_message)
        return
    pills_html = "".join(
        f'<span class="rc-pill rc-pill-{variant}">{html.escape(item)}</span>'
        for item in items
    )
    st.markdown(f'<div class="rc-pills">{pills_html}</div>', unsafe_allow_html=True)


def _render_colored_section(
    title: str,
    items: list[str],
    color_cls: str,
    empty_message: str,
    *,
    numbered: bool = False,
) -> None:
    """Render a coordinated colored dashboard card for analysis lists."""
    safe_title = html.escape(title)
    if not items:
        body_html = f'<p class="ats-sec-empty">{html.escape(empty_message)}</p>'
    else:
        tag = "ol" if numbered else "ul"
        li_html = "".join(f"<li>{html.escape(item)}</li>" for item in items)
        body_html = f'<{tag} class="ats-sec-list">{li_html}</{tag}>'

    st.markdown(
        f"""
        <div class="ats-section-box {color_cls}">
            <div class="ats-sec-title">{safe_title}</div>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_match_label(score: float) -> tuple[str, str]:
    """Map keyword match percentage to a descriptive label and non-error pill style."""
    if score >= 70.0:
        return "Strong Match", "rc-pill-green"
    if score >= 40.0:
        return "Moderate Match", "rc-pill-blue"
    return "Needs Improvement", "rc-pill-orange"


def _render_score_ring_svg(score: float, theme: str = "light") -> str:
    """Build a crisp 156px SVG circular progress ring adapted for Light/Dark mode."""
    t = _get_theme_tokens(theme)
    clamped = min(max(score, 0.0), 100.0)
    radius = 60
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1 - clamped / 100.0)
    return (
        f'<svg class="ats-score-ring" width="156" height="156" viewBox="0 0 156 156" '
        f'role="img" aria-label="Keyword match {clamped:.1f} percent">'
        f'<defs>'
        f'<linearGradient id="atsScoreGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="#2563EB"/>'
        f'<stop offset="100%" stop-color="#7C3AED"/>'
        f'</linearGradient>'
        f'</defs>'
        f'<circle cx="78" cy="78" r="{radius}" fill="none" stroke="{t["ring_track"]}" stroke-width="12"/>'
        f'<circle cx="78" cy="78" r="{radius}" fill="none" stroke="url(#atsScoreGrad)" stroke-width="12" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{offset:.2f}" transform="rotate(-90 78 78)"/>'
        f'<text x="78" y="85" text-anchor="middle" font-size="26" font-weight="700" '
        f'fill="{t["ring_text"]}">{clamped:.1f}%</text>'
        f'</svg>'
    )


def _get_ats_badge(status_label: str) -> str:
    """Return pill CSS class matching ATS status label."""
    if status_label == "ATS Friendly":
        return "rc-pill-green"
    if status_label == "Needs Minor Fixes":
        return "rc-pill-blue"
    return "rc-pill-orange"


def _render_match_score_dashboard(
    parsed_resume: ParsedResume,
    match_result: MatchResult,
    ai_analysis: GeminiAnalysisResult | None,
    ats_result: ATSEvaluationResult | None = None,
    ats_error: str | None = None,
    theme: str = "light",
) -> None:
    """Render top-level ATS analytics cards, score rationale, and document telemetry."""
    if ai_analysis is not None:
        display_score = ai_analysis.match_score
        missing_count = len(ai_analysis.missing_skills)
        missing_label = "Required skills missing"
        ai_card_value = "Completed"
        ai_card_sub = (
            f"Model: {html.escape(ai_analysis.model_used)} · "
            f"{len(ai_analysis.strengths)} strengths · "
            f"{len(ai_analysis.recommendations)} actions"
        )
        matched_summary = (
            f"{len(ai_analysis.matched_skills)} matched AI skills · "
            f"Weighted fit score"
        )
        ring_svg = _render_score_ring_svg(display_score, theme=theme)
        match_label, match_pill_cls = _get_match_label(display_score)
        match_big_html = f'<div class="ats-match-big">{display_score}%</div>'
        match_meta_sub = (
            f"Weighted AI evaluation · Keyword overlap {match_result.keyword_match_score}% · "
            f"{matched_summary}"
        )
        ring_wrap = f'<div class="ats-score-ring-wrap">{ring_svg}</div>' if ring_svg else ""
    else:
        missing_count = len(match_result.missing_keywords)
        missing_label = "Missing JD keywords (preview)"
        ai_card_value = "Unavailable"
        ai_card_sub = "AI evaluation failed — no AI score assigned"
        ring_wrap = ""
        match_label, match_pill_cls = "AI Score Unavailable", "rc-pill-orange"
        match_big_html = '<div class="ats-stat-value-muted">Unavailable</div>'
        match_meta_sub = (
            f"AI evaluation required for overall score · "
            f"Baseline keyword overlap: {match_result.keyword_match_score}%"
        )

    if ats_result is not None:
        ats_pill_cls = _get_ats_badge(ats_result.status_label)
        passed_checks = sum(1 for chk in ats_result.checks if chk.status == "pass")
        ats_value_html = (
            f'<div class="ats-stat-value">{ats_result.ats_score}%</div>'
            f'<div><span class="rc-pill {ats_pill_cls}">{html.escape(ats_result.status_label)}</span></div>'
        )
        ats_sub_text = (
            f"{passed_checks}/{len(ats_result.checks)} hygiene checks passed · "
            f"Independent of Job Match Score"
        )
    else:
        ats_value_html = '<div class="ats-stat-value-muted">Unavailable</div>'
        ats_sub_text = (
            html.escape(ats_error)
            if ats_error
            else "ATS formatting evaluation could not be completed for this PDF."
        )

    # Top 4 analytics cards rendered in a responsive CSS Grid container to prevent overflow/overlap
    kpi_grid_html = (
        '<div class="ats-kpi-shell">'
        '<div class="ats-kpi-grid">'
        f'<div class="ats-stat-card ats-card-match">'
        f'{ring_wrap}'
        f'<div class="ats-match-meta">'
        f'<div class="ats-stat-label">📊 Overall Resume Match</div>'
        f'{match_big_html}'
        f'<div><span class="rc-pill {match_pill_cls}">{match_label}</span></div>'
        f'<div class="ats-stat-sub">{match_meta_sub}</div>'
        f'</div>'
        f'</div>'
        '<div class="ats-stat-card ats-card-purple">'
        '<div>'
        '<div class="ats-stat-label">🛡️ ATS Compatibility</div>'
        f'{ats_value_html}'
        '</div>'
        f'<div class="ats-stat-sub">{ats_sub_text}</div>'
        '</div>'
        f'<div class="ats-stat-card ats-card-orange">'
        f'<div>'
        f'<div class="ats-stat-label">⚠️ Missing Skills</div>'
        f'<div class="ats-stat-value">{missing_count}</div>'
        f'</div>'
        f'<div class="ats-stat-sub">{missing_label}</div>'
        f'</div>'
        f'<div class="ats-stat-card ats-card-teal">'
        f'<div>'
        f'<div class="ats-stat-label">✨ AI Insights</div>'
        f'<div class="ats-stat-value-muted">{ai_card_value}</div>'
        f'</div>'
        f'<div class="ats-stat-sub">{ai_card_sub}</div>'
        f'</div>'
        '</div>'
        '</div>'
    )
    st.markdown(kpi_grid_html, unsafe_allow_html=True)

    # Compact document telemetry strip
    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.metric("PDF Pages", parsed_resume.page_count)
    m2.metric("Resume Words", parsed_resume.word_count)
    m3.metric("JD Words", match_result.jd_word_count)
    m4.metric("Keyword Match", f"{match_result.keyword_match_score}%")

    st.info(
        "**Score Note:** Overall Resume Match is calculated transparently using weighted "
        "evaluation dimensions: Technical Skills (35%), Experience (25%), Projects (20%), "
        "Education (10%), and Keywords & Responsibilities (10%). "
        "Keyword Match shows literal normalized JD overlap and is not an AI hiring probability."
    )


def _render_dimension_breakdown(ai_analysis: GeminiAnalysisResult) -> None:
    """Render weighted dimension scores and evidence-backed score explanations."""
    st.subheader("📈 Score Breakdown & Evidence")
    _render_colored_section(
        "📝 Evaluation Summary",
        [ai_analysis.summary],
        "ats-sec-blue",
        "No evaluation summary provided.",
    )

    exp = ai_analysis.score_explanations
    dimensions = [
        (
            "🛠️ Technical Skills Match",
            DEFAULT_SCORING_WEIGHTS["technical_skills"],
            ai_analysis.technical_skills_score,
            exp.technical_skills or "Evaluated required vs. candidate technical skills coverage.",
            "#2563EB",
        ),
        (
            "💼 Experience Match",
            DEFAULT_SCORING_WEIGHTS["experience"],
            ai_analysis.experience_score,
            exp.experience or "Evaluated relevance of internships/work history to role seniority.",
            "#7C3AED",
        ),
        (
            "🚀 Projects Match",
            DEFAULT_SCORING_WEIGHTS["projects"],
            ai_analysis.projects_score,
            exp.projects or "Evaluated practical implementation and technologies demonstrated in projects.",
            "#0D9488",
        ),
        (
            "🎓 Education Match",
            DEFAULT_SCORING_WEIGHTS["education"],
            ai_analysis.education_score,
            exp.education or "Evaluated degrees, coursework, and certifications against JD expectations.",
            "#16A34A",
        ),
        (
            "🔑 Keywords & Responsibilities",
            DEFAULT_SCORING_WEIGHTS["keywords"],
            ai_analysis.keywords_score,
            exp.keywords or "Evaluated contextual presence of role keywords and responsibilities.",
            "#F59E0B",
        ),
    ]

    def _dim_card_html(
        label: str, weight: float, score: float, reason: str, accent: str
    ) -> str:
        clamped = min(max(score, 0.0), 100.0)
        return (
            f'<div class="ats-dim-card">'
            f'<div class="ats-dim-head">'
            f'<div class="ats-dim-title-wrap"><span class="ats-dim-title">{html.escape(label)}</span>'
            f'<span class="ats-dim-weight">{int(round(weight * 100))}% weight</span></div>'
            f'<span class="ats-dim-score">{clamped:.1f}%</span>'
            f'</div>'
            f'<div class="ats-dim-bar-track">'
            f'<div class="ats-dim-bar-fill" style="width:{clamped:.1f}%;background:{accent};"></div>'
            f'</div>'
            f'<p class="ats-dim-why">{html.escape(reason)}</p>'
            f'</div>'
        )

    cards_html = "".join(_dim_card_html(*dim) for dim in dimensions)
    st.markdown(f'<div class="ats-dim-grid">{cards_html}</div>', unsafe_allow_html=True)

    st.caption(
        f"Weighted Formula: "
        f"0.35×{ai_analysis.technical_skills_score:.1f} + "
        f"0.25×{ai_analysis.experience_score:.1f} + "
        f"0.20×{ai_analysis.projects_score:.1f} + "
        f"0.10×{ai_analysis.education_score:.1f} + "
        f"0.10×{ai_analysis.keywords_score:.1f} = **{ai_analysis.match_score:.1f}%**"
    )


def _render_interview_questions(questions: list[str]) -> None:
    """Render the five Gemini-generated interview questions in purple-accented cards."""
    st.subheader("🎯 Interview Questions")
    st.caption(
        "Five screening questions grounded in your resume experience and target job description."
    )

    if not questions:
        st.info("Interview questions are not included in this evaluation.")
        return

    for idx, question in enumerate(questions, start=1):
        with st.container(border=True):
            st.markdown(f"**Q{idx}.** {question}")

    if questions:
        formatted_questions = "\n".join(
            f"{idx}. {question}" for idx, question in enumerate(questions, start=1)
        )
        with st.expander("Copy all interview questions", expanded=False):
            st.caption("Use the copy icon in the top-right corner of the block below.")
            st.code(formatted_questions, language="markdown")


def _render_skills_comparison(
    match_result: MatchResult,
    ai_analysis: GeminiAnalysisResult | None,
) -> None:
    """Render Matched Skills (green) and Missing Skills (orange) cards."""
    st.subheader("🧩 Matched Skills & Missing Skills")

    if ai_analysis is not None:
        total_evaluated = len(ai_analysis.matching_skills) + len(ai_analysis.required_skills_missing)
        if total_evaluated > 0:
            st.progress(len(ai_analysis.matching_skills) / total_evaluated)
            st.caption(
                f"Matched {len(ai_analysis.matching_skills)} of {total_evaluated} identified role skills."
            )

        col_match, col_miss = st.columns(2, gap="medium")
        with col_match:
            with st.container(border=True):
                st.markdown(f"#### ✅ Matched Skills ({len(ai_analysis.matching_skills)})")
                _render_pills(
                    ai_analysis.matching_skills,
                    "green",
                    "No direct skill overlap identified.",
                )
        with col_miss:
            with st.container(border=True):
                st.markdown(
                    f"#### ⚠️ Missing Skills ({len(ai_analysis.required_skills_missing)})"
                )
                _render_pills(
                    ai_analysis.required_skills_missing,
                    "orange",
                    "No missing required skills identified.",
                )

        with st.expander(
            f"All Relevant Skills Found in Resume ({len(ai_analysis.relevant_skills_found)})",
            expanded=False,
        ):
            _render_pills(
                ai_analysis.relevant_skills_found,
                "blue",
                "No relevant skills explicitly identified in the resume.",
            )
    else:
        col_match, col_miss = st.columns(2, gap="medium")
        with col_match:
            with st.container(border=True):
                st.markdown(
                    f"#### ✅ Matched Keywords ({len(match_result.matched_keywords)})"
                )
                _render_pills(
                    match_result.matched_keywords,
                    "green",
                    "No direct keyword matches were found.",
                )
        with col_miss:
            with st.container(border=True):
                st.markdown(
                    f"#### ⚠️ Missing Keywords Preview ({len(match_result.missing_keywords)})"
                )
                if match_result.missing_keywords:
                    _render_pills(match_result.missing_keywords, "orange", "")
                else:
                    st.success("All identified job description keywords appear in the resume.")


def _render_ats_compatibility_section(
    ats_result: ATSEvaluationResult | None,
    ats_error: str | None,
) -> None:
    """Render explainable ATS formatting/parseability checks and scope limitations."""
    st.subheader("🛡️ ATS Compatibility & Formatting Analysis")
    if ats_result is None:
        st.warning(
            ats_error or "ATS compatibility evaluation could not be completed for this PDF."
        )
        return

    status_styles = {
        "pass": ("PASS", "#16A34A", "rc-pill-green"),
        "warn": ("WARN", "#F59E0B", "rc-pill-orange"),
        "fail": ("FAIL", "#DC2626", "rc-pill-orange"),
    }

    cards_html = ""
    for chk in ats_result.checks:
        badge_label, bar_color, pill_cls = status_styles.get(
            chk.status, ("INFO", "#2563EB", "rc-pill-blue")
        )
        pct = round((chk.score / chk.max_score) * 100, 1) if chk.max_score > 0 else 0.0
        cards_html += (
            '<div class="ats-dim-card">'
            '<div class="ats-dim-head">'
            f'<div class="ats-dim-title-wrap"><span class="ats-dim-title">{html.escape(chk.name)}</span>'
            f'<span class="rc-pill {pill_cls}">{badge_label}</span></div>'
            f'<span class="ats-dim-score">{chk.score}/{chk.max_score}</span>'
            '</div>'
            '<div class="ats-dim-bar-track">'
            f'<div class="ats-dim-bar-fill" style="width:{pct:.1f}%;background:{bar_color};"></div>'
            '</div>'
            f'<p class="ats-dim-why">{html.escape(chk.details)}</p>'
            '</div>'
        )
    st.markdown(f'<div class="ats-dim-grid">{cards_html}</div>', unsafe_allow_html=True)

    if ats_result.warnings or ats_result.suggestions:
        col_warn, col_sug = st.columns(2, gap="medium")
        with col_warn:
            _render_colored_section(
                "⚠️ ATS Parsing Warnings",
                ats_result.warnings,
                "ats-sec-orange",
                "No structural ATS parsing warnings detected.",
            )
        with col_sug:
            _render_colored_section(
                "🛠️ ATS Formatting Suggestions",
                ats_result.suggestions,
                "ats-sec-blue",
                "No formatting adjustments required.",
                numbered=True,
            )

    with st.expander("ℹ️ Supported ATS Checks & Limitations", expanded=False):
        c_sup, c_lim = st.columns(2, gap="medium")
        with c_sup:
            _render_colored_section(
                "Checks Performed",
                ats_result.supported_checks,
                "ats-sec-green",
                "No checks recorded.",
            )
        with c_lim:
            _render_colored_section(
                "Scope & Known Limitations",
                ats_result.unsupported_limitations,
                "ats-sec-purple",
                "No limitations recorded.",
            )


def _render_results(results: dict[str, Any], theme: str = "light") -> None:
    """Render persisted screening results in a clean ATS analytics hierarchy."""
    parsed_resume: ParsedResume = results["parsed_resume"]
    match_result: MatchResult = results["match_result"]
    ai_analysis: GeminiAnalysisResult | None = results["ai_analysis"]
    ai_error: str | None = results["ai_error"]
    ats_result: ATSEvaluationResult | None = results.get("ats_result")
    ats_error: str | None = results.get("ats_error")
    job_title: str = results.get("job_title", "")
    company_name: str = results.get("company_name", "")

    if ai_error:
        st.warning(
            "PDF extraction and baseline keyword matching succeeded, "
            "but Gemini AI analysis could not be completed."
        )
    elif ai_analysis is not None:
        fallback_note = (
            f" (fallback from `{GEMINI_MODEL}`)"
            if ai_analysis.model_used != GEMINI_MODEL
            else ""
        )
        st.success(
            f"Screening complete via `{ai_analysis.model_used}`{fallback_note}."
        )

    if job_title or company_name:
        role_parts = [part for part in (job_title, company_name) if part]
        st.caption(f"Target Role: **{' · '.join(role_parts)}**")

    # Top-level 4 analytics cards + telemetry
    _render_match_score_dashboard(
        parsed_resume,
        match_result,
        ai_analysis,
        ats_result=ats_result,
        ats_error=ats_error,
        theme=theme,
    )

    if ai_analysis is not None:
        _render_dimension_breakdown(ai_analysis)

    # Dedicated ATS formatting & parseability breakdown (independent of Job Match Score)
    _render_ats_compatibility_section(ats_result, ats_error)

    # Matched Skills & Missing Skills
    _render_skills_comparison(match_result, ai_analysis)

    if ai_analysis is None:
        st.error(ai_error or "Gemini AI analysis is unavailable.")
    else:
        col_exp, col_proj = st.columns(2, gap="medium")
        with col_exp:
            _render_colored_section(
                "💼 Relevant Experience",
                ai_analysis.relevant_experience,
                "ats-sec-purple",
                "No directly relevant work experience stated in the resume.",
            )
        with col_proj:
            _render_colored_section(
                "🛠️ Project Analysis",
                ai_analysis.project_analysis,
                "ats-sec-teal",
                "No relevant project experience explicitly stated in the resume.",
            )

        # Coordinated colored analysis sections
        col_str, col_weak = st.columns(2, gap="medium")
        with col_str:
            _render_colored_section(
                "✅ Resume Strengths",
                ai_analysis.strengths,
                "ats-sec-green",
                "No specific strengths highlighted.",
            )
        with col_weak:
            _render_colored_section(
                "🟠 Areas for Improvement",
                ai_analysis.weaknesses,
                "ats-sec-orange",
                "No specific areas for improvement highlighted.",
            )

        _render_colored_section(
            "💡 Actionable Recommendations",
            ai_analysis.recommendations,
            "ats-sec-blue",
            "No actionable recommendations provided.",
            numbered=True,
        )

        # Interview Questions
        if ai_analysis.interview_questions:
            _render_interview_questions(ai_analysis.interview_questions)

    # Compact inspection drawers for baseline keyword breakdown & extracted PDF text
    with st.expander("🔎 Baseline Keyword Overlap Details", expanded=False):
        ratio = (
            len(match_result.matched_keywords) / match_result.total_jd_keywords
            if match_result.total_jd_keywords > 0
            else 0.0
        )
        st.progress(min(max(ratio, 0.0), 1.0))
        st.caption(
            f"Matched {len(match_result.matched_keywords)} of "
            f"{match_result.total_jd_keywords} identified job description keywords."
        )
        kw1, kw2 = st.columns(2, gap="medium")
        with kw1:
            st.markdown("**Matched Keywords**")
            _render_pills(
                match_result.matched_keywords,
                "green",
                "No direct keyword matches were found.",
            )
        with kw2:
            st.markdown("**Missing Keywords (Preview)**")
            _render_pills(
                match_result.missing_keywords,
                "orange",
                "All identified job description keywords appear in the resume.",
            )

    with st.expander("📄 Extracted PDF Text", expanded=False):
        st.caption(
            f"Pages: {parsed_resume.page_count} · "
            f"Words: {parsed_resume.word_count:,} · "
            f"Characters: {parsed_resume.char_count:,}"
        )
        st.text_area(
            "Extracted content",
            value=parsed_resume.text,
            height=340,
            label_visibility="collapsed",
        )


def _get_streamlit_secret_api_key() -> str | None:
    """Safely read GEMINI_API_KEY from Streamlit secrets when available."""
    try:
        secret_value = st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None
    if isinstance(secret_value, str):
        cleaned = secret_value.strip()
        return cleaned or None
    return None


def _build_analysis_cache_key(
    pdf_bytes: bytes,
    job_description: str,
    *,
    job_title: str = "",
    company_name: str = "",
) -> str:
    """Return a deterministic key for identical resume PDF bytes, JD, and target role."""
    digest = hashlib.sha256()
    digest.update(b"v3\x00")
    digest.update(pdf_bytes)
    digest.update(b"\x00")
    digest.update(job_description.strip().encode("utf-8"))
    digest.update(b"\x00")
    digest.update(job_title.strip().encode("utf-8"))
    digest.update(b"\x00")
    digest.update(company_name.strip().encode("utf-8"))
    return digest.hexdigest()


def _run_analysis(
    uploaded_file: Any,
    job_description: str,
    *,
    job_title: str = "",
    company_name: str = "",
) -> None:
    """Validate inputs, execute parsing/matching/AI analysis, and store results."""
    if uploaded_file is None:
        st.warning("Please upload a PDF resume before clicking Analyze Resume.")
        return

    if uploaded_file.size == 0:
        st.error("The uploaded PDF file is empty. Please upload a valid resume PDF.")
        return

    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        st.error(
            f"The uploaded file exceeds the {MAX_FILE_SIZE_MB} MB limit. "
            "Please upload a smaller PDF."
        )
        return

    if not job_description.strip():
        st.warning("Please enter a job description before clicking Analyze Resume.")
        return

    pdf_bytes = uploaded_file.getvalue()
    cache_key = _build_analysis_cache_key(
        pdf_bytes,
        job_description,
        job_title=job_title,
        company_name=company_name,
    )
    analysis_cache = st.session_state.get(_ANALYSIS_CACHE_KEY)
    if isinstance(analysis_cache, dict) and cache_key in analysis_cache:
        cached = analysis_cache[cache_key]
        if isinstance(cached.get("ai_analysis"), GeminiAnalysisResult):
            st.session_state[_ANALYSIS_STATE_KEY] = {
                "parsed_resume": cached["parsed_resume"],
                "match_result": cached["match_result"],
                "ats_result": cached.get("ats_result"),
                "ats_error": cached.get("ats_error"),
                "ai_analysis": cached["ai_analysis"],
                "ai_error": None,
                "job_title": job_title,
                "company_name": company_name,
            }
            return

    try:
        with st.spinner("Extracting PDF text and calculating baseline keyword match..."):
            parsed_resume = extract_text_from_pdf(pdf_bytes)
            match_result = analyze_resume_against_job(
                resume_text=parsed_resume.text,
                job_description=job_description,
            )
    except ResumeParsingError as exc:
        st.error(f"PDF Extraction Error: {exc}")
        return
    except JobMatchError as exc:
        st.error(f"Job Matching Error: {exc}")
        return
    except Exception:
        st.error(
            "An unexpected error occurred while reading your resume. "
            "Please verify your PDF and try again."
        )
        return

    ats_result: ATSEvaluationResult | None = None
    ats_error: str | None = None
    try:
        ats_result = evaluate_resume_ats(pdf_bytes, parsed_resume.text)
    except ATSEvaluationError as exc:
        ats_error = f"ATS Evaluation Error: {exc}"
    except Exception:
        ats_error = "ATS compatibility evaluation could not be completed due to an unexpected error."

    ai_analysis: GeminiAnalysisResult | None = None
    ai_error: str | None = None
    with st.status("Running Gemini AI resume analysis...", expanded=True) as status_box:
        def _update_status(message: str) -> None:
            status_box.update(label=message, state="running")
            status_box.write(message)

        try:
            ai_analysis = analyze_resume_with_gemini(
                resume_text=parsed_resume.text,
                job_description=job_description,
                status_callback=_update_status,
                api_key=_get_streamlit_secret_api_key(),
            )
            status_box.update(
                label=f"Gemini AI analysis complete (model: {ai_analysis.model_used}).",
                state="complete",
                expanded=False,
            )
        except GeminiConfigError as exc:
            ai_error = f"Configuration Error: {exc}"
        except GeminiRateLimitError as exc:
            ai_error = f"Rate Limit / Quota Error: {exc}"
        except GeminiValidationError as exc:
            ai_error = f"AI Response Validation Error: {exc}"
        except GeminiAPIError as exc:
            ai_error = f"Gemini API Error: {exc}"
        except JobMatchError as exc:
            ai_error = f"Input Error: {exc}"
        except Exception:
            ai_error = (
                "An unexpected error occurred while generating the AI analysis. "
                "Please try again."
            )

        if ai_error:
            status_box.write(ai_error)
            status_box.update(
                label="Gemini AI analysis could not be completed.",
                state="error",
                expanded=True,
            )

    if ai_analysis is not None:
        if not isinstance(analysis_cache, dict):
            analysis_cache = {}
        if len(analysis_cache) >= _MAX_CACHED_ANALYSES:
            oldest_key = next(iter(analysis_cache))
            analysis_cache.pop(oldest_key, None)
        analysis_cache[cache_key] = {
            "parsed_resume": parsed_resume,
            "match_result": match_result,
            "ats_result": ats_result,
            "ats_error": ats_error,
            "ai_analysis": ai_analysis,
        }
        st.session_state[_ANALYSIS_CACHE_KEY] = analysis_cache

    st.session_state[_ANALYSIS_STATE_KEY] = {
        "parsed_resume": parsed_resume,
        "match_result": match_result,
        "ats_result": ats_result,
        "ats_error": ats_error,
        "ai_analysis": ai_analysis,
        "ai_error": ai_error,
        "job_title": job_title,
        "company_name": company_name,
    }


def _render_input_workspace() -> tuple[Any, str, str, str, bool]:
    """Render two visually distinct SaaS intake cards plus the Analyze CTA button."""
    col_upload, col_jd = st.columns([5, 7], gap="medium")
    uploader_version = st.session_state.get(_UPLOADER_VERSION_KEY, 0)

    with col_upload:
        with st.container(border=True):
            st.markdown("#### 📄 Candidate Resume")
            st.markdown(
                f'<div class="rc-upload-hint">Supported format: <strong>PDF</strong> (text-based) · '
                f'Max size: <strong>{MAX_FILE_SIZE_MB} MB</strong></div>',
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Upload Resume PDF",
                type=["pdf"],
                accept_multiple_files=False,
                key=f"resume_pdf_uploader_{uploader_version}",
                help=f"Upload a text-based PDF resume up to {MAX_FILE_SIZE_MB} MB.",
            )

            if uploaded_file is not None:
                file_size_kb = uploaded_file.size / 1024
                safe_name = html.escape(str(uploaded_file.name))
                st.markdown(
                    f'<div class="rc-upload-ok"><strong>Selected PDF:</strong> {safe_name} '
                    f'({file_size_kb:.1f} KB)</div>',
                    unsafe_allow_html=True,
                )

    with col_jd:
        with st.container(border=True):
            st.markdown("#### 💼 Target Job Description")
            meta_col1, meta_col2 = st.columns(2, gap="small")
            with meta_col1:
                raw_title = st.text_input(
                    "Job Title (optional)",
                    placeholder="e.g. Software Developer",
                )
            with meta_col2:
                raw_company = st.text_input(
                    "Company Name (optional)",
                    placeholder="e.g. Acme Tech",
                )

            job_description = st.text_area(
                "Job Description",
                height=145,
                placeholder=(
                    "Paste the role responsibilities, required skills, and qualifications here..."
                ),
            )
            if job_description.strip():
                jd_words = len(job_description.split())
                st.caption(f"Word count: {jd_words:,}")

    job_title = raw_title.strip() if isinstance(raw_title, str) else ""
    company_name = raw_company.strip() if isinstance(raw_company, str) else ""

    analyze_clicked = st.button(
        "✨ Analyze Resume",
        type="primary",
        use_container_width=True,
    )

    if uploaded_file is not None and not analyze_clicked:
        replace_clicked = st.button(
            "Clear / Replace Uploaded PDF",
            key="clear_upload_button",
        )
        if replace_clicked:
            st.session_state[_UPLOADER_VERSION_KEY] = uploader_version + 1
            st.rerun()

    return uploaded_file, job_description, job_title, company_name, analyze_clicked


def _render_interview_prep_page() -> None:
    """Render the dedicated Interview Preparation workspace."""
    _render_hero_banner(
        "Interview Preparation",
        "Practice with five screening questions tailored to your resume and target role.",
    )

    stored_results = st.session_state.get(_ANALYSIS_STATE_KEY)
    if stored_results is None:
        with st.container(border=True):
            st.info(
                "No screening analysis is available in this session yet. "
                "Select **Dashboard** or **Resume Analysis** in the sidebar to screen a resume."
            )
        return

    ai_analysis: GeminiAnalysisResult | None = stored_results.get("ai_analysis")
    ai_error: str | None = stored_results.get("ai_error")
    if ai_analysis is None:
        st.error(
            ai_error
            or "Interview questions could not be generated for the current analysis."
        )
        return

    _render_interview_questions(ai_analysis.interview_questions)


def _render_about_page() -> None:
    """Render the About page detailing ATS pipeline behavior, scoring, and privacy."""
    _render_hero_banner(
        "About AI Resume Analyzer",
        "How candidate PDFs are parsed, scored for keyword overlap, and analyzed with Gemini AI.",
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.subheader("Screening Pipeline")
            st.markdown(
                "1. **PDF Extraction (PyMuPDF)**: Extracts selectable text from uploaded PDFs in memory.\n"
                "2. **Baseline Keyword Match**: Computes literal token overlap between the job description and resume.\n"
                f"3. **Gemini AI Screening (`{GEMINI_MODEL}`)**: Produces structured JSON insights validated with Pydantic, "
                f"with bounded retries and automatic fallback to `{GEMINI_FALLBACK_MODEL}` on transient errors."
            )

    with col2:
        with st.container(border=True):
            st.subheader("Accuracy & Privacy")
            st.markdown(
                "- **Strict Grounding**: Gemini is instructed never to invent skills, qualifications, projects, or achievements.\n"
                "- **Honest Scoring**: Keyword Match % reflects literal word overlap—not an AI hiring probability.\n"
                "- **Key Protection**: Your `GEMINI_API_KEY` is loaded privately (OS env > Streamlit Secrets > `.env`) and never logged or displayed."
            )


def main() -> None:
    """Run the Streamlit AI Resume Analyzer application."""
    st.set_page_config(
        page_title="AI Resume Analyzer",
        page_icon="📄",
        layout="wide",
    )

    theme = _render_theme_toggle()
    _inject_styles(theme)
    active_page = _render_sidebar()

    if active_page == "Interview Preparation":
        _render_interview_prep_page()
        return

    if active_page == "About":
        _render_about_page()
        return

    if active_page == "Dashboard":
        _render_hero_banner(
            "AI Resume Analyzer",
            "Analyze your resume, identify skill gaps, and improve your job readiness with Gemini AI.",
        )
    else:
        _render_hero_banner(
            "Resume Analysis",
            "Analyze your resume, identify skill gaps, and improve your job readiness with Gemini AI.",
        )

    uploaded_file, job_description, job_title, company_name, analyze_clicked = (
        _render_input_workspace()
    )

    if analyze_clicked:
        # Clear any prior analysis before running a new one.
        st.session_state.pop(_ANALYSIS_STATE_KEY, None)
        _run_analysis(
            uploaded_file,
            job_description,
            job_title=job_title,
            company_name=company_name,
        )

    stored_results = st.session_state.get(_ANALYSIS_STATE_KEY)
    if stored_results is not None:
        st.divider()
        header_col, action_col = st.columns([5, 1], vertical_alignment="center")
        with header_col:
            st.subheader("📊 Analysis Dashboard")
        with action_col:
            clear_clicked = st.button("Clear Results", key="clear_results_button")

        if clear_clicked and not analyze_clicked:
            st.session_state.pop(_ANALYSIS_STATE_KEY, None)
            return
        _render_results(stored_results, theme=theme)


if __name__ == "__main__":
    main()
