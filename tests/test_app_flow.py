"""Integration tests for app.py workflow and graceful degradation on Gemini failures."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app
import job_matcher


class _DummyContext:
    """Minimal stand-in for st.container, st.sidebar, st.tabs, st.columns, and st.status."""

    def __init__(self, st_mock: MagicMock) -> None:
        self._st_mock = st_mock

    def __enter__(self) -> _DummyContext:
        return self

    def __exit__(self, *_args) -> None:
        return None

    def __getattr__(self, name: str):
        return getattr(self._st_mock, name)

    def update(self, **_kwargs) -> None:
        return None

    def write(self, *_args, **_kwargs) -> None:
        return None


def _build_mock_streamlit(
    *,
    uploaded_file,
    job_description: str,
    analyze_clicked: bool = True,
    clear_clicked: bool = False,
    session_state: dict | None = None,
):
    """Create a lightweight mock of the streamlit module used by app.main()."""
    st_mock = MagicMock()
    st_mock.session_state = {} if session_state is None else session_state
    st_mock.sidebar = _DummyContext(st_mock)
    st_mock.file_uploader.return_value = uploaded_file
    st_mock.text_area.return_value = job_description

    def _button_side_effect(*args, **kwargs):
        if kwargs.get("key") == "clear_results_button" or (args and args[0] == "Clear Results"):
            return clear_clicked
        return analyze_clicked

    st_mock.button.side_effect = _button_side_effect
    st_mock.spinner.side_effect = lambda *_args, **_kwargs: _DummyContext(st_mock)
    st_mock.status.side_effect = lambda *_args, **_kwargs: _DummyContext(st_mock)
    st_mock.container.side_effect = lambda **_kwargs: _DummyContext(st_mock)
    st_mock.columns.side_effect = lambda spec, **_kwargs: [
        _DummyContext(st_mock) for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    st_mock.tabs.side_effect = lambda labels: [_DummyContext(st_mock) for _ in labels]
    return st_mock


def test_app_keeps_pdf_extraction_and_keyword_match_when_gemini_fails(make_pdf_bytes) -> None:
    """Gemini API failure must not prevent displaying extracted PDF text and keyword score."""
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )

    with patch.object(app, "st", st_mock), \
         patch.object(
             app,
             "analyze_resume_with_gemini",
             side_effect=job_matcher.GeminiAPIError("503 UNAVAILABLE", status_code=503),
         ):
        app.main()

    # PDF extraction & keyword metrics were computed and displayed
    metric_calls = [call.args for call in st_mock.metric.call_args_list]
    assert ("PDF Pages", 1) in metric_calls
    assert ("Keyword Match", "75.0%") in metric_calls

    # Extracted PDF text was placed in the text_area viewer
    text_area_values = [
        call.kwargs.get("value")
        for call in st_mock.text_area.call_args_list
        if "value" in call.kwargs
    ]
    assert any("Jane Doe" in val for val in text_area_values)

    # Clear warning and error displayed for Gemini failure without crashing
    st_mock.warning.assert_called_once()
    st_mock.error.assert_called_once_with("Gemini API Error: 503 UNAVAILABLE")


def test_app_happy_path_renders_ai_sections_and_disclaimer(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Happy path should render metrics, keyword disclaimer, and all AI sections."""
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    with patch.object(app, "st", st_mock), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis):
        app.main()

    st_mock.error.assert_not_called()
    info_texts = [str(call.args[0]) for call in st_mock.info.call_args_list if call.args]
    assert any("not an AI hiring probability" in txt for txt in info_texts)

    markdown_texts = [str(call.args[0]) for call in st_mock.markdown.call_args_list if call.args]
    assert any("**Q5.**" in txt for txt in markdown_texts)


def test_app_validates_missing_file_and_empty_jd(make_pdf_bytes) -> None:
    """App should warn gracefully when PDF or job description is missing."""
    st_no_file = _build_mock_streamlit(uploaded_file=None, job_description="Python JD")
    with patch.object(app, "st", st_no_file):
        app.main()
    st_no_file.warning.assert_called_once()

    pdf_bytes = make_pdf_bytes(["Jane Doe"])
    uploaded = SimpleNamespace(name="r.pdf", size=len(pdf_bytes), getvalue=lambda: pdf_bytes)
    st_no_jd = _build_mock_streamlit(uploaded_file=uploaded, job_description="   ")
    with patch.object(app, "st", st_no_jd):
        app.main()
    st_no_jd.warning.assert_called_once()


def test_app_validates_empty_and_oversized_pdf() -> None:
    """App should show errors for zero-byte and >10 MB PDF uploads."""
    empty_upload = SimpleNamespace(name="empty.pdf", size=0, getvalue=lambda: b"")
    st_empty = _build_mock_streamlit(uploaded_file=empty_upload, job_description="Python JD")
    with patch.object(app, "st", st_empty):
        app.main()
    st_empty.error.assert_called_once()

    big_upload = SimpleNamespace(
        name="huge.pdf",
        size=app.MAX_FILE_SIZE_BYTES + 1,
        getvalue=lambda: b"x",
    )
    st_big = _build_mock_streamlit(uploaded_file=big_upload, job_description="Python JD")
    with patch.object(app, "st", st_big):
        app.main()
    st_big.error.assert_called_once()


def test_app_results_persist_across_streamlit_reruns_and_clear_properly(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Results stay visible on rerun, clear on Clear Results, and clear on new analysis."""
    shared_state: dict = {}
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    # 1. Initial Analyze Resume click stores results in session_state
    st_first = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_first), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis) as mock_ai:
        app.main()
    assert mock_ai.call_count == 1
    assert app._ANALYSIS_STATE_KEY in shared_state

    # 2. Subsequent rerun (analyze_clicked=False) still renders stored results without re-calling AI
    st_rerun = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=False,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_rerun), \
         patch.object(app, "extract_text_from_pdf") as mock_pdf, \
         patch.object(app, "analyze_resume_with_gemini") as mock_ai_rerun:
        app.main()
    mock_pdf.assert_not_called()
    mock_ai_rerun.assert_not_called()
    metric_calls = [call.args for call in st_rerun.metric.call_args_list]
    assert ("PDF Pages", 1) in metric_calls
    assert ("Keyword Match", "75.0%") in metric_calls
    markdown_texts = [str(call.args[0]) for call in st_rerun.markdown.call_args_list if call.args]
    assert any("**Q5.**" in txt for txt in markdown_texts)

    # 3. Clicking Clear Results removes persisted results
    st_clear = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=False,
        clear_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_clear):
        app.main()
    assert app._ANALYSIS_STATE_KEY not in shared_state
    st_clear.metric.assert_not_called()

    # 4. Starting a new analysis with invalid input clears any prior persisted results
    shared_state[app._ANALYSIS_STATE_KEY] = {"stale": True}
    st_new_invalid = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="   ",
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_new_invalid):
        app.main()
    assert app._ANALYSIS_STATE_KEY not in shared_state
    st_new_invalid.warning.assert_called_once()


def test_app_navigation_pages_and_optional_role_metadata(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """All sidebar navigation pages work functionally and optional role metadata renders."""
    shared_state: dict = {}
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    # Run Dashboard analysis with optional job title & company name
    st_dash = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=True,
        session_state=shared_state,
    )
    st_dash.radio.return_value = "Dashboard"
    st_dash.text_input.side_effect = ["Staff Python Engineer", "Acme Cloud"]

    with patch.object(app, "st", st_dash), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis):
        app.main()

    assert shared_state[app._ANALYSIS_STATE_KEY]["job_title"] == "Staff Python Engineer"
    assert shared_state[app._ANALYSIS_STATE_KEY]["company_name"] == "Acme Cloud"

    # Interview Preparation page renders the 5 questions and copyable markdown block
    st_interview = _build_mock_streamlit(
        uploaded_file=None,
        job_description="",
        analyze_clicked=False,
        session_state=shared_state,
    )
    st_interview.radio.return_value = "Interview Preparation"
    with patch.object(app, "st", st_interview):
        app.main()
    interview_md = [str(c.args[0]) for c in st_interview.markdown.call_args_list if c.args]
    assert any("**Q5.**" in txt for txt in interview_md)
    st_interview.code.assert_called_once()

    # About page renders cleanly without errors
    st_about = _build_mock_streamlit(
        uploaded_file=None,
        job_description="",
        analyze_clicked=False,
        session_state=shared_state,
    )
    st_about.radio.return_value = "About"
    with patch.object(app, "st", st_about):
        app.main()
    st_about.error.assert_not_called()


def test_app_match_score_labels_and_ats_compatibility_rendered(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Verify match score descriptive labels, 156px ring, and real ATS Compatibility card."""
    assert app._get_match_label(85.0) == ("Strong Match", "rc-pill-green")
    assert app._get_match_label(55.0) == ("Moderate Match", "rc-pill-blue")
    assert app._get_match_label(20.0) == ("Needs Improvement", "rc-pill-orange")
    assert 'width="156" height="156"' in app._render_score_ring_svg(75.0)

    pdf_bytes = make_pdf_bytes(["Jane Doe\njane@example.com\n+1 555 234 5678\nEXPERIENCE\n- Python FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    with patch.object(app, "st", st_mock), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis):
        app.main()

    html_blocks = [str(c.args[0]) for c in st_mock.markdown.call_args_list if c.args]
    combined = "\n".join(html_blocks)
    assert "Strong Match" in combined
    assert "ATS Compatibility" in combined
    assert "Not evaluated" not in combined
    assert "Independent of Job Match Score" in combined
    assert "ATS Compatibility &amp; Formatting Analysis" in combined or "ATS Compatibility & Formatting Analysis" in "".join(
        str(c.args[0]) for c in st_mock.subheader.call_args_list if c.args
    )
    assert "ats-card-orange" in combined


def test_app_reads_streamlit_secrets_and_handles_missing_secrets_file(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """app.py reads st.secrets['GEMINI_API_KEY'] when present and falls back cleanly if missing."""
    # Case 1: st.secrets has GEMINI_API_KEY -> passed to analyze_resume_with_gemini
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    st_with_secret = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )
    st_with_secret.secrets = {"GEMINI_API_KEY": "  st_cloud_secret_key  "}
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    with patch.object(app, "st", st_with_secret), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis) as mock_ai:
        app.main()
    assert mock_ai.call_args.kwargs["api_key"] == "st_cloud_secret_key"

    # Case 2: missing secrets.toml / KeyError -> returns None cleanly without crashing
    class _MissingSecrets:
        def __getitem__(self, _key: str):
            raise FileNotFoundError("No secrets.toml found")

    st_missing = MagicMock()
    st_missing.secrets = _MissingSecrets()
    with patch.object(app, "st", st_missing):
        assert app._get_streamlit_secret_api_key() is None


def test_app_status_progress_updates_and_no_duplicate_gemini_calls_on_reruns(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Verify Streamlit status box receives live progress updates and reruns do not re-call Gemini."""
    shared_state: dict = {}
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)
    status_updates: list[tuple[str, str | None]] = []
    status_writes: list[str] = []

    class _TrackingStatus(_DummyContext):
        def update(self, **kwargs) -> None:
            status_updates.append((kwargs.get("label", ""), kwargs.get("state")))

        def write(self, msg, *_args, **_kwargs) -> None:
            status_writes.append(str(msg))

    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=True,
        session_state=shared_state,
    )
    st_mock.status.side_effect = lambda *_args, **_kwargs: _TrackingStatus(st_mock)

    def _fake_gemini(resume_text, job_description, status_callback=None, api_key=None):
        status_callback("Running attempt 1/3 with 'gemini-3.8-flash'...")
        status_callback("Model 'gemini-3.8-flash' returned temporary error (504). Retrying in 2s (retry 1/2)...")
        status_callback("Running attempt 2/3 with 'gemini-3.8-flash'...")
        return analysis

    with patch.object(app, "st", st_mock), \
         patch.object(app, "analyze_resume_with_gemini", side_effect=_fake_gemini) as mock_ai:
        app.main()

    assert mock_ai.call_count == 1
    assert any("Running attempt 2/3" in lbl for lbl, _ in status_updates)
    assert any(state == "complete" for _, state in status_updates)
    assert len(status_writes) == 3

    # Reruns without clicking Analyze Resume must never invoke Gemini again
    for _ in range(2):
        st_rerun = _build_mock_streamlit(
            uploaded_file=uploaded_file,
            job_description="Looking for Python FastAPI Docker engineer.",
            analyze_clicked=False,
            session_state=shared_state,
        )
        with patch.object(app, "st", st_rerun), \
             patch.object(app, "analyze_resume_with_gemini") as mock_ai_rerun:
            app.main()
        mock_ai_rerun.assert_not_called()


def test_app_handles_rate_limit_error_cleanly(make_pdf_bytes) -> None:
    """429 GeminiRateLimitError surfaces cleanly without breaking PDF or keyword results."""
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )

    with patch.object(app, "st", st_mock), \
         patch.object(
             app,
             "analyze_resume_with_gemini",
             side_effect=job_matcher.GeminiRateLimitError("Quota exceeded (429)", status_code=429),
         ):
        app.main()

    metric_calls = [call.args for call in st_mock.metric.call_args_list]
    assert ("PDF Pages", 1) in metric_calls
    assert ("Keyword Match", "75.0%") in metric_calls
    st_mock.error.assert_called_once_with("Rate Limit / Quota Error: Quota exceeded (429)")


def test_app_light_and_dark_theme_toggle_and_persistence_across_reruns(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Theme defaults to Light Mode, switches to Dark Mode, and persists across reruns."""
    shared_state: dict = {}
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    # 1. Default Light Mode (#F3F6FC background)
    st_light = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=True,
        session_state=shared_state,
    )
    st_light.toggle.return_value = False
    with patch.object(app, "st", st_light), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis):
        app.main()
    assert shared_state[app._THEME_STATE_KEY] == "light"
    light_html = "\n".join(str(c.args[0]) for c in st_light.markdown.call_args_list if c.args)
    assert "#F3F6FC" in light_html
    assert "#0D9488" in light_html

    # 2. Switch to Dark Mode (#0F172A main background, #1E293B card background)
    st_dark = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=False,
        session_state=shared_state,
    )
    st_dark.toggle.return_value = True
    with patch.object(app, "st", st_dark):
        app.main()
    assert shared_state[app._THEME_STATE_KEY] == "dark"
    dark_html = "\n".join(str(c.args[0]) for c in st_dark.markdown.call_args_list if c.args)
    assert "#0F172A" in dark_html
    assert "#1E293B" in dark_html
    assert "#475569" in dark_html
    assert "#FFFFFF" in dark_html
    assert "stAlertContainer" in dark_html
    assert "ats-card-purple" in dark_html
    assert "ats-card-teal" in dark_html
    assert "ats-sec-green" in dark_html

    # 3. Subsequent rerun keeps Dark Mode persisted in session_state (toggle initialized to True)
    st_rerun = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=False,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_rerun):
        app.main()
    assert st_rerun.toggle.call_args.kwargs["value"] is True
    assert shared_state[app._THEME_STATE_KEY] == "dark"


def test_file_uploader_dark_and_light_mode_styles() -> None:
    """File uploader dropzone, browse button, icons, and chips adapt to Dark and Light modes."""
    dark_css = app._build_theme_css("dark")
    assert "--ats-upload-bg: #1E293B;" in dark_css
    assert "--ats-upload-border: #64748B;" in dark_css
    assert "--ats-text: #F8FAFC;" in dark_css
    assert "--ats-muted: #CBD5E1;" in dark_css
    assert "--ats-upload-btn-bg: #2563EB;" in dark_css
    assert "--ats-upload-btn-fg: #FFFFFF;" in dark_css
    assert "--ats-upload-btn-hover: #3B82F6;" in dark_css
    assert "border: 1px dashed var(--ats-upload-border) !important;" in dark_css
    for selector in (
        'section[data-testid="stFileUploaderDropzone"]',
        'div[data-testid="stFileUploaderDropzone"]',
        'div[data-testid="stFileUploaderDropzoneInstructions"]',
        'div[data-testid="stFileChip"]',
        'div[data-testid="stFileChipName"]',
        'small[data-testid="stFileChipDeleteBtn"]',
        'div[data-testid="stFileUploaderFile"]',
    ):
        assert selector in dark_css

    light_css = app._build_theme_css("light")
    assert "--ats-upload-bg: #FFFFFF;" in light_css
    assert "--ats-text: #0F172A;" in light_css
    assert "--ats-muted: #64748B;" in light_css
    assert "#1E293B" not in light_css


def test_app_deduplicates_repeated_requests_and_retries_after_failures(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Identical resume + JD reuses cached AI results; transient failures are not cached."""
    shared_state: dict = {}
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)

    # 1. Failed Gemini attempt must NOT be cached, so a retry proceeds cleanly
    st_fail = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_fail), \
         patch.object(
             app,
             "analyze_resume_with_gemini",
             side_effect=job_matcher.GeminiAPIError("503 UNAVAILABLE", status_code=503),
         ) as mock_fail:
        app.main()
    assert mock_fail.call_count == 1
    assert app._ANALYSIS_CACHE_KEY not in shared_state

    # 2. Succeeding call populates both active result and in-session cache
    st_ok = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_ok), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis) as mock_ok:
        app.main()
    assert mock_ok.call_count == 1
    assert len(shared_state[app._ANALYSIS_CACHE_KEY]) == 1

    # 3. Clicking Analyze again with identical PDF + JD must skip duplicate Gemini call
    st_repeat = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="  Looking for Python FastAPI Docker engineer.  ",
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_repeat), \
         patch.object(app, "analyze_resume_with_gemini") as mock_repeat:
        app.main()
    mock_repeat.assert_not_called()
    assert shared_state[app._ANALYSIS_STATE_KEY]["ai_analysis"] == analysis


def test_app_evaluates_distinct_jds_and_resumes_independently(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Test 5 & 6: Same resume vs 2 JDs, and 2 resumes vs same JD produce distinct evaluations."""
    shared_state: dict = {}
    pdf_a = make_pdf_bytes(["Alice\nPython FastAPI PostgreSQL AWS Backend Developer"])
    pdf_b = make_pdf_bytes(["Bob\nReact TypeScript Tailwind CSS Frontend Engineer"])

    upload_a = SimpleNamespace(name="alice.pdf", size=len(pdf_a), getvalue=lambda: pdf_a)
    upload_b = SimpleNamespace(name="bob.pdf", size=len(pdf_b), getvalue=lambda: pdf_b)

    high_payload = dict(sample_analysis_payload)
    low_payload = {
        **sample_analysis_payload,
        "technical_skills_score": 15,
        "experience_score": 20,
        "projects_score": 20,
        "education_score": 70,
        "keywords_score": 15,
        "matched_skills": [],
        "missing_skills": ["Python", "FastAPI", "PostgreSQL", "AWS"],
        "summary": "Frontend React skill set does not align with Python Backend JD.",
    }
    res_high = job_matcher.GeminiAnalysisResult.model_validate(high_payload)
    res_low = job_matcher.GeminiAnalysisResult.model_validate(low_payload)

    jd_backend = "Backend Python FastAPI PostgreSQL AWS Engineer"
    jd_frontend = "Frontend React TypeScript Tailwind CSS Engineer"

    # 1. Alice vs Backend JD -> high score
    st_1 = _build_mock_streamlit(
        uploaded_file=upload_a,
        job_description=jd_backend,
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_1), \
         patch.object(app, "analyze_resume_with_gemini", return_value=res_high) as mock_1:
        app.main()
    assert mock_1.call_count == 1
    score_alice_backend = shared_state[app._ANALYSIS_STATE_KEY]["ai_analysis"].match_score

    # 2. Same resume (Alice) vs completely different Frontend JD -> re-calls Gemini & differs
    st_2 = _build_mock_streamlit(
        uploaded_file=upload_a,
        job_description=jd_frontend,
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_2), \
         patch.object(app, "analyze_resume_with_gemini", return_value=res_low) as mock_2:
        app.main()
    assert mock_2.call_count == 1
    score_alice_frontend = shared_state[app._ANALYSIS_STATE_KEY]["ai_analysis"].match_score
    assert score_alice_backend != score_alice_frontend

    # 3. Different resume (Bob) vs Backend JD -> re-calls Gemini & differs from Alice
    st_3 = _build_mock_streamlit(
        uploaded_file=upload_b,
        job_description=jd_backend,
        analyze_clicked=True,
        session_state=shared_state,
    )
    with patch.object(app, "st", st_3), \
         patch.object(app, "analyze_resume_with_gemini", return_value=res_low) as mock_3:
        app.main()
    assert mock_3.call_count == 1
    assert shared_state[app._ANALYSIS_STATE_KEY]["ai_analysis"].match_score < score_alice_backend


def test_app_invalid_gemini_json_shows_error_without_fake_score(make_pdf_bytes) -> None:
    """Test 7: Invalid Gemini JSON response must surface error cleanly without a fake AI score."""
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )

    with patch.object(app, "st", st_mock), \
         patch.object(
             app,
             "analyze_resume_with_gemini",
             side_effect=job_matcher.GeminiValidationError("Gemini returned a response that is not valid JSON."),
         ):
        app.main()

    st_mock.error.assert_called_once_with(
        "AI Response Validation Error: Gemini returned a response that is not valid JSON."
    )
    combined = "\n".join(str(c.args[0]) for c in st_mock.markdown.call_args_list if c.args)
    assert "AI Score Unavailable" in combined
    assert "33%" not in combined
    assert "33.0%" not in combined


def test_app_renders_transparent_dimension_breakdown_and_evidence(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Dashboard must display overall score, 5 dimension scores with weights, evidence, and sections."""
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )

    with patch.object(app, "st", st_mock), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis):
        app.main()

    combined = "\n".join(str(c.args[0]) for c in st_mock.markdown.call_args_list if c.args)
    for expected in (
        "Overall Resume Match",
        "84.8%",
        "Technical Skills Match",
        "35% weight",
        "Experience Match",
        "25% weight",
        "Projects Match",
        "20% weight",
        "Education Match",
        "10% weight",
        "Keywords &amp; Responsibilities",
        "Relevant Experience",
        "Project Analysis",
        "Resume Strengths",
        "Areas for Improvement",
        "Actionable Recommendations",
    ):
        assert expected in combined, f"Missing expected dashboard text: {expected}"


def test_app_handles_poorly_formatted_or_corrupted_pdf() -> None:
    """Test 8: Corrupted/unreadable PDF shows meaningful validation error without calling Gemini."""
    bad_upload = SimpleNamespace(
        name="broken.pdf",
        size=24,
        getvalue=lambda: b"not-a-valid-pdf-stream",
    )
    st_mock = _build_mock_streamlit(
        uploaded_file=bad_upload,
        job_description="Python Developer",
    )
    with patch.object(app, "st", st_mock), \
         patch.object(app, "analyze_resume_with_gemini") as mock_ai:
        app.main()
    mock_ai.assert_not_called()
    st_mock.error.assert_called_once()
    assert "PDF Extraction Error" in st_mock.error.call_args.args[0]


def test_dashboard_responsive_grid_and_overflow_css() -> None:
    """Dashboard cards must use responsive CSS Grid, border-box sizing, and overflow protection."""
    css = app._build_theme_css("light")
    for expected_rule in (
        ".ats-kpi-shell",
        ".ats-kpi-grid",
        "grid-template-columns: minmax(360px, 1.65fr) repeat(3, minmax(185px, 1fr));",
        ".ats-dim-grid",
        "repeat(auto-fit, minmax(min(100%, 260px), 1fr))",
        "box-sizing: border-box;",
        "min-width: 0;",
        "overflow-wrap: break-word;",
        "@container kpi-shell (max-width: 1040px)",
        "@media (max-width: 1024px)",
        "@media (max-width: 768px)",
    ):
        assert expected_rule in css, f"Missing CSS rule: {expected_rule}"


def test_app_high_ats_score_independent_of_low_job_match_score(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """Well-formatted resume gets high ATS Compatibility even when Job Match Score is low."""
    clean_backend_resume = (
        "Jane Doe\n"
        "jane.doe@example.com | +1 415 555 0192 | https://linkedin.com/in/janedoe\n\n"
        "SUMMARY\n"
        "Backend engineer experienced in Python microservices, databases, and automation.\n\n"
        "EXPERIENCE\n"
        "Backend Engineer | Acme Cloud | 2022 - Present\n"
        "- Built FastAPI services serving 50M requests/day in production.\n"
        "- Optimized PostgreSQL schemas and Redis caching layers.\n"
        "- Automated CI/CD tests and container deployments.\n\n"
        "PROJECTS\n"
        "API Gateway Monitor\n"
        "- Implemented latency histograms and alerting scripts.\n\n"
        "TECHNICAL SKILLS\n"
        "Python, FastAPI, PostgreSQL, Redis, Docker, Git\n\n"
        "EDUCATION\n"
        "B.S. Computer Science, 2021\n"
    )
    pdf_bytes = make_pdf_bytes([clean_backend_resume])
    uploaded_file = SimpleNamespace(
        name="clean_backend.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    low_match_payload = {
        **sample_analysis_payload,
        "technical_skills_score": 5,
        "experience_score": 10,
        "projects_score": 10,
        "education_score": 50,
        "keywords_score": 5,
        "matched_skills": [],
        "missing_skills": ["Figma", "Adobe XD", "UI Wireframing", "Prototyping"],
        "summary": "Backend engineering resume does not align with Graphic & UI Design JD.",
    }
    low_analysis = job_matcher.GeminiAnalysisResult.model_validate(low_match_payload)
    shared_state: dict = {}
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Lead UI/UX Designer requiring Figma, Adobe XD, prototyping, user research.",
        session_state=shared_state,
    )

    with patch.object(app, "st", st_mock), \
         patch.object(app, "analyze_resume_with_gemini", return_value=low_analysis):
        app.main()

    stored = shared_state[app._ANALYSIS_STATE_KEY]
    assert stored["ai_analysis"].match_score < 25.0
    assert stored["ats_result"].ats_score >= 90.0
    assert stored["ats_result"].status_label == "ATS Friendly"


def test_app_handles_ats_evaluation_failure_gracefully(
    make_pdf_bytes, sample_analysis_payload
) -> None:
    """If ATS evaluation raises an error, UI degrades gracefully without fabricating an ATS score."""
    pdf_bytes = make_pdf_bytes(["Jane Doe\nPython FastAPI SQL Engineer"])
    uploaded_file = SimpleNamespace(
        name="resume.pdf",
        size=len(pdf_bytes),
        getvalue=lambda: pdf_bytes,
    )
    analysis = job_matcher.GeminiAnalysisResult.model_validate(sample_analysis_payload)
    st_mock = _build_mock_streamlit(
        uploaded_file=uploaded_file,
        job_description="Looking for Python FastAPI Docker engineer.",
    )

    with patch.object(app, "st", st_mock), \
         patch.object(app, "evaluate_resume_ats", side_effect=app.ATSEvaluationError("Layout parser error")), \
         patch.object(app, "analyze_resume_with_gemini", return_value=analysis):
        app.main()

    combined = "\n".join(str(c.args[0]) for c in st_mock.markdown.call_args_list if c.args)
    assert "Layout parser error" in combined
    assert "84.8%" in combined  # Job match analysis still succeeded
    st_mock.warning.assert_called_once()
