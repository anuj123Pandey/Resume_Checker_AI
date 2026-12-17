# AI Resume Analyzer (`Resume_Checker`)

An interactive **Applicant Tracking System (ATS) Compatibility** and **AI Job Match** dashboard built with **Python**, **Streamlit**, **PyMuPDF**, **Pydantic**, and the **Google Gemini API**.

Upload a text-based PDF resume, paste a target job description, and receive:
1. A transparent, evidence-backed **Job Match Score** across five weighted role-fit dimensions.
2. An independent **ATS Compatibility Score** evaluating PDF parseability, structure, contact details, section headings, and layout risks.
3. Structured **Gemini AI insights**, matched/missing skill normalization, actionable recommendations, and **5 tailored interview questions**.

---

## 1. Project Overview

Students, fresh graduates, and job seekers often face two opaque hurdles when applying online:
1. **Formatting & parsing barriers:** Automated Applicant Tracking Systems can misread multi-column layouts, tables, missing section headings, or image-locked resume text before a recruiter ever sees the resume.
2. **Role alignment ambiguity:** Generic keyword counters dilute technical matches with boilerplate prose and treat equivalent skills (such as `JS` vs. `JavaScript` or `Java` vs. `Java Programming`) as mismatches.

**AI Resume Analyzer** solves both problems in one transparent workflow without fabricating scores, qualifications, or hiring probabilities:
- **In-memory PDF extraction** (`resume_parser.py`) using **PyMuPDF** (`pymupdf`).
- **Independent ATS formatting & parseability evaluation** (`ats_evaluator.py`) using PyMuPDF block, table, link, and text-density analysis.
- **Weighted role matching & skill normalization + Gemini AI screening** (`job_matcher.py`) validated strictly with **Pydantic**.
- **Interactive Light/Dark Mode SaaS dashboard** (`app.py`) built in **Streamlit**.

---

## 2. Features

- **PDF Resume Upload & Validation**:
  - Upload text-based `.pdf` files up to **10 MB** with filename/size telemetry and a **Clear / Replace Uploaded PDF** action.
  - Detects and reports clear errors for empty, corrupted, password-protected, zero-page, or image-only/scanned PDFs.
- **Job Description Intake**:
  - Job description text area with live word counter plus optional **Job Title** and **Company Name** fields.
- **Weighted Job Match Score Dashboard**:
  - Calculates the overall match percentage deterministically from five evaluated dimensions:
    - **Technical Skills Matching (35%)**
    - **Relevant Experience (25%)** — adapted fairly for entry-level/fresher roles when prior industry experience is not required
    - **Projects & Practical Implementation (20%)**
    - **Education & Qualifications (10%)**
    - **Job-Specific Keywords & Responsibilities (10%)** — ignores isolated keyword stuffing
  - Displays circular progress visualization, descriptive fit badge (**Strong Match**, **Moderate Match**, or **Needs Improvement**), dimension-by-dimension progress bars, score explanations with resume/JD evidence, and the exact weighted formula calculation.
  - Never falls back to a synthetic default percentage when Gemini AI fails (shows `AI Score Unavailable` plus surfaced error details).
- **Skill Normalization & Missing Skills Identification**:
  - Normalizes equivalent skill names (`Java` ↔ `Java Programming`, `JS` ↔ `JavaScript`, `React` ↔ `React.js`, `Postgres` ↔ `PostgreSQL`, `K8s` ↔ `Kubernetes`, `Node` ↔ `Node.js`) while strictly separating distinct technologies (e.g., `Java` is never matched to `JavaScript`).
  - Displays both **Matched Skills** and **Missing Skills**, plus expandable baseline normalized keyword overlap details and extracted PDF text.
- **Gemini AI Insights, Recommendations & Interview Prep**:
  - Produces structured Pydantic-validated JSON containing an executive **Summary**, **Relevant Experience**, **Project Analysis**, **Strengths**, **Areas for Improvement**, **Actionable Recommendations**, and **5 tailored interview questions** (with a dedicated **Interview Preparation** view and copyable Markdown block).
- **ATS Compatibility Evaluation & Breakdown**:
  - Runs independently of the job description and Job Match Score using a 100-point rubric across 5 checks.
  - Displays the overall ATS score (`ATS Friendly`, `Needs Minor Fixes`, or `ATS Risk`), per-check pass/warn/fail cards with exact point deductions, parsing warnings, formatting suggestions, and explicit scope limitations.
- **Responsive UI, Dark/Light Theme & Caching**:
  - Working top-right **Light / Dark Mode** toggle (`st.toggle`) persisted in `st.session_state`.
  - Responsive CSS Grid dashboard layout preventing card overlap across desktop, tablet, and mobile viewports.
  - SHA-256 session result caching deduplicates repeat clicks on identical inputs, while **Clear Results** resets active dashboard state cleanly.
- **Resilient API & Secret Handling**:
  - Primary model `gemini-3.5-flash-lite` with `12,000 ms` request timeout, `2048` max output tokens, bounded retry (`MAX_RETRIES = 1`, `0.5 s` backoff) on transient `500/502/503/504`/timeout errors, automatic fallback verification to `gemini-3.1-flash-lite`, separate `429` rate-limit handling (`GeminiRateLimitError`), and automatic API key redaction in errors.

---

## 3. ATS Compatibility Evaluation

### What ATS Means
An **Applicant Tracking System (ATS)** parses uploaded resumes into structured database fields (contact info, experience, education, skills) before recruiters filter or review candidates. Poor PDF structure can break text extraction even when a candidate is highly qualified.

### ATS Compatibility vs. Job Match Score

| Aspect | ATS Compatibility (`ats_evaluator.py`) | Job Match Score (`job_matcher.py`) |
| --- | --- | --- |
| **Purpose** | Measures **resume parseability and formatting hygiene** | Measures **candidate-to-role fit** against a specific JD |
| **Depends on Job Description?** | **No** — evaluated purely from the PDF structure & text | **Yes** — requires both the resume and a job description |
| **Uses Gemini AI?** | **No** — deterministic local inspection via PyMuPDF | **Yes** (weighted AI dimensions) + baseline keyword overlap |
| **Example** | A cleanly formatted Python resume scored against a UI Designer JD gets high **ATS Compatibility** and low **Job Match Score** | A strong-fit resume exported as a broken multi-column table can score high **Job Match** yet show **ATS Risk** warnings |

### The 5 ATS Evaluation Categories (100-Point Scale)

Every point deduction includes an explicit recorded reason:

| Category | Max Points | What Is Evaluated |
| --- | ---: | --- |
| **1. PDF Readability & Text Extraction** | 20 | Unlocked/valid PDF status, selectable text presence, replacement/control glyph ratio (`\ufffd`), sparse word count (`< 50` words), and excessive page count (`> 3` pages). |
| **2. Contact Information** | 15 | Plain-text email format (`7` pts), standard 10–15 digit phone format (`5` pts), and LinkedIn/GitHub/portfolio URL in text or PDF link annotations (`3` pts). |
| **3. Standard Section Headings** | 20 | Line-level detection of standard headings: **Experience** (`5` pts), **Education** (`5` pts), **Skills** (`5` pts), and **Projects / Summary** (`5` pts). |
| **4. Layout & Parsing Complexity** | 25 | Geometry-based checks via PyMuPDF:<br>• **Multi-column blocks (`-6` pts)**: Reported as a potential ATS reading-order risk (`warn`), not an automatic failure.<br>• **Table grids (`-6` pts)**: Detected via `page.find_tables()`.<br>• **Image dependency (`-8` pts)**: Small decorative icons/logos on text-complete pages incur **0 deduction**; penalized only when graphics dominate (`>= 25%` page area) or coincide with sparse selectable text (`< 40` words).<br>• **Fragmented text boxes (`-5` pts)**: Disjoint small text blocks (`>= 25` blocks averaging `< 3.5` words/block). |
| **5. Content Structure & Readability** | 20 | Balanced word volume (`150–1500` words), line/paragraph separation (flagging dense walls of text), and consistent bullet-point formatting. |

**Score Labels**:
- **`80 – 100%`**: `ATS Friendly`
- **`55 – 79.9%`**: `Needs Minor Fixes`
- **`0 – 54.9%`**: `ATS Risk`

### PDF Inspection Technology & Known Limitations
- **Inspection Engine**: Built on **PyMuPDF (`pymupdf`)** using `page.get_text("text")`, `page.get_text("blocks")`, `page.get_links()`, `page.get_images()`, `page.get_image_info()`, and `page.find_tables()`.
- **Why the score does not guarantee universal ATS acceptance**:
  - Commercial ATS platforms (Workday, Greenhouse, Lever, Taleo, etc.) use proprietary, differing parsers that this tool does not execute directly.
  - PyMuPDF geometry heuristics cannot inspect every visual formatting nuance (e.g., typography aesthetics, color contrast, or borderless visual grids).
  - OCR is not run on raster graphics; image reliance is inferred conservatively from image size and sparse selectable text.
  - Version 1 inspects **PDF** files only (DOCX/RTF XML internals are not analyzed).

---

## 4. Technology Stack

| Category | Technology / Version |
| --- | --- |
| **Programming Language** | Python (`3.10+` recommended; verified locally on Python `3.15.0`) |
| **Web Framework & UI** | Streamlit (`streamlit==1.67.0`) + responsive HTML/CSS/SVG styling |
| **PDF Processing & ATS Inspection** | PyMuPDF (`pymupdf==1.28.2`) |
| **AI Integration & Models** | Google GenAI SDK (`google-genai==3.6.1`) — `gemini-3.5-flash-lite` (primary), `gemini-3.1-flash-lite` (fallback) |
| **Schema & Data Validation** | Pydantic (`pydantic==2.14.4`) |
| **Environment Configuration** | python-dotenv (`python-dotenv==1.2.4`), OS env vars, Streamlit `st.secrets` |
| **Testing** | pytest (`pytest==9.2.0` in `requirements-dev.txt`) + `streamlit.testing.v1.AppTest` |
| **Deployment Platform** | Streamlit Community Cloud |

---

## 5. Installation and Setup (Windows CMD)

### Prerequisites
- Python `3.10` or newer installed and added to `PATH`
- Git installed
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### Windows Command Prompt (`cmd`) Steps

1. **Clone the repository and enter the project folder**:
   ```cmd
   git clone https://github.com/anuj123Pandey/Resume_Checker_AI.git
   cd Resume_Checker_AI
   ```

2. **Create a virtual environment**:
   ```cmd
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   ```cmd
   venv\Scripts\activate.bat
   ```
   *(If using PowerShell instead of CMD, run `.\venv\Scripts\Activate.ps1`.)*

4. **Install runtime dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

5. *(Optional)* **Install development/testing dependencies**:
   ```cmd
   pip install -r requirements-dev.txt
   ```

6. **Configure `GEMINI_API_KEY`** (see [Section 6](#6-environment-variables) below).

7. **Run the Streamlit application**:
   ```cmd
   streamlit run app.py
   ```
   Streamlit will open or print the local app URL (typically `http://localhost:8501`).

---

## 6. Environment Variables

The application loads `GEMINI_API_KEY` in strict precedence order:
1. **OS environment variable** (`os.getenv("GEMINI_API_KEY")`)
2. **Streamlit Secrets** (`st.secrets["GEMINI_API_KEY"]`)
3. **Local `.env` file** loaded via `python-dotenv` (`override=False`)

Placeholder values (`your_gemini_api_key_here`) and blank strings are rejected with a clear `GeminiConfigError`, and surfaced errors automatically redact any API key text.

### Option A: Local `.env` File
Create a `.env` file in the project root (already excluded by `.gitignore`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Or set it temporarily in **Windows CMD** for the current session:
```cmd
set GEMINI_API_KEY=your_gemini_api_key_here
```

### Option B: Streamlit Secrets (Local or Streamlit Community Cloud)
For local secrets testing, create `.streamlit\secrets.toml` (also excluded by `.gitignore`):
```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```
On **Streamlit Community Cloud**, add `GEMINI_API_KEY = "your_gemini_api_key_here"` at the top level under **App settings → Secrets**.

> **Security Note:** Never commit `.env`, `.streamlit/secrets.toml`, or real API keys to GitHub.

---

## 7. Testing

All automated tests run deterministically offline using in-memory PyMuPDF PDFs and mocked Gemini API responses (no live API quota consumed).

1. Ensure test dependencies are installed (`venv` active):
   ```cmd
   pip install -r requirements-dev.txt
   ```
2. Run the full test suite:
   ```cmd
   python -m pytest -v
   ```
   *(Current suite covers `96` tests across `tests/test_ats_evaluator.py`, `tests/test_job_matcher.py`, `tests/test_resume_parser.py`, and `tests/test_app_flow.py`.)*

---

## 8. Deployment

- **GitHub Repository**: [https://github.com/anuj123Pandey/Resume_Checker_AI](https://github.com/anuj123Pandey/Resume_Checker_AI)
- **Live Application URL**: `<add-your-streamlit-cloud-app-url>` *(Deploy from GitHub via Streamlit Community Cloud and replace this placeholder with your live `*.streamlit.app` URL.)*

### Deploy to Streamlit Community Cloud
1. Push your repository to GitHub (ensure `.env`, `.streamlit/secrets.toml`, and `venv/` remain ignored in `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Choose `anuj123Pandey/Resume_Checker_AI`, select your branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
5. Click **Deploy**. Streamlit Community Cloud installs dependencies from `requirements.txt` and starts `app.py`.

---

## 9. Project Structure

```text
Resume_Checker/
├── .streamlit/
│   └── config.toml                # Light base theme and Inter font configuration
├── tests/
│   ├── conftest.py                # Shared pytest fixtures (in-memory PDF & API helpers)
│   ├── test_app_flow.py           # Streamlit UI flow, theme, caching, and integration tests
│   ├── test_ats_evaluator.py      # Standalone ATS compatibility & layout unit tests
│   ├── test_job_matcher.py        # Weighted scoring, skill normalization, retry/fallback & schema tests
│   └── test_resume_parser.py      # PyMuPDF PDF extraction and validation tests
├── .env                           # Local environment variables (gitignored; do not commit)
├── .gitignore                     # Excludes venv, .env, secrets, and Python/pytest caches
├── app.py                         # Streamlit dashboard UI, session caching, and analysis orchestration
├── ats_evaluator.py               # Standalone PDF ATS compatibility & formatting evaluator
├── job_matcher.py                 # Weighted job matching, skill normalization, and Gemini integration
├── resume_parser.py               # PyMuPDF PDF text extraction and validation
├── requirements.txt               # Runtime Python dependencies
├── requirements-dev.txt           # Development/testing dependencies (pytest)
└── README.md                      # Project documentation
```

---

## 10. Limitations and Future Improvements

### Current Scope & Known Limitations (Implemented Behavior)
- **PDF-only upload**: Supports text-based PDF files up to 10 MB; `.docx`/`.rtf` files and scanned image-only PDFs without selectable text are not supported yet.
- **ATS evaluation heuristics**: Uses PyMuPDF text/block/table/image geometry rather than vendor-specific ATS engines; cannot inspect every visual formatting nuance or OCR text inside images.
- **AI evaluation dependency**: Baseline keyword matching and ATS Compatibility run locally, while weighted AI insights and interview questions require a valid `GEMINI_API_KEY` and Gemini API connectivity.

### Planned Improvements
- **DOCX Resume Support**: Add `.docx` parsing and XML-level ATS structure checks.
- **OCR Fallback for Scanned PDFs**: Optional OCR extraction when selectable text is absent.
- **Exportable Screening Reports**: Download the Job Match breakdown, ATS Compatibility audit, and interview questions as PDF or Markdown.
- **Multi-JD Side-by-Side Comparison**: Compare one resume against multiple target job descriptions in one view.

---

## 11. Screenshots

> _Placeholder section — capture and link screenshots in a `docs/` folder when ready._

- **Screenshot 1**: _Light & Dark Mode Dashboard — PDF Resume Upload & Target Job Description Intake_
- **Screenshot 2**: _Overall Resume Match, ATS Compatibility, Missing Skills & AI Insights Cards_
- **Screenshot 3**: _5-Dimension Weighted Score Breakdown, ATS Formatting Report & Skill Pills_
- **Screenshot 4**: _Interview Preparation — Five Tailored Screening Questions_
