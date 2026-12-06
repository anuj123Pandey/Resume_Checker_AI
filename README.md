# AI Resume & Job Matcher

An Applicant Tracking System (ATS)-inspired resume screening and job alignment dashboard built with **Python**, **Streamlit**, **PyMuPDF**, **Pydantic**, and the **Google Gemini API**.

Upload a PDF resume, paste a target job description, and review both a deterministic keyword overlap score and a structured Gemini AI screening report—without fabricating skills, experience, or hiring probabilities.

---

## 1. Project Overview

**AI Resume & Job Matcher** helps job seekers and reviewers evaluate how well a PDF resume aligns with a target job description. It combines:

- **In-memory PDF parsing** using PyMuPDF (`pymupdf`) to extract clean text from text-based PDFs.
- **Deterministic baseline keyword matching** to compute literal keyword overlap between the job description and the resume.
- **Structured Gemini AI analysis** (`gemini-3.8-flash` with automatic fallback to `gemini-3.5-flash-lite` on `503 UNAVAILABLE`) validated through a strict **Pydantic** schema.

> **Important Note on Scoring:** The **Keyword Match** percentage measures literal word overlap between the resume and job description. It is **not** an AI hiring probability, and **ATS Compatibility** is currently displayed as **Not evaluated**.

---

## 2. Key Features

- **PDF Resume Upload & Extraction**:
  - Upload text-based PDF files up to 10 MB with clear filename and size feedback plus a **Clear / Replace Uploaded PDF** option.
  - Validates and reports clear errors for empty, corrupted, password-protected, zero-page, or image-only/scanned PDFs.
- **Job Description Intake**:
  - Clean job description text area with live word count and optional **Job Title** and **Company Name** fields.
- **Match Score Dashboard**:
  - Prominent circular progress indicator with descriptive match label (**Strong Match**, **Moderate Match**, or **Needs Improvement**).
  - Four analytics cards covering **Match Score**, **ATS Compatibility** (*Not evaluated*), **Missing Skills**, and **AI Insights**, plus document telemetry (`PDF Pages`, `Resume Words`, `JD Words`, `Keyword Match`).
- **Baseline Keyword Matching**:
  - Recognizes technical tokens including `C`, `R`, `.NET`, `C++`, `C#`, `Node.js`, and `CI/CD` while filtering out numeric noise (such as `5+` or `3.5`).
  - Displays matched and missing keywords cleanly even if the Gemini API is unavailable.
- **Structured Gemini AI Screening**:
  - Generates validated JSON covering:
    - Relevant skills found
    - Matching skills
    - Required skills missing
    - Resume strengths and weaknesses
    - Specific improvement suggestions
    - Relevant project experience
    - Exactly **5** tailored interview questions (with an expandable copyable Markdown block)
  - Grounded strictly in the provided resume text and job description.
- **Resilient API Handling**:
  - Configured with a `30,000 ms` HTTP request timeout, up to 2 exponential-backoff retries on transient errors (`500`, `502`, `503`, `504`, and timeouts), and automatic fallback model verification (`gemini-3.5-flash-lite`) when the primary model returns `503`.
  - Redacts `GEMINI_API_KEY` from surfaced error messages and never logs or prints secrets.
- **Session Persistence & Navigation**:
  - Preserves screening results across Streamlit reruns via `st.session_state`, with an explicit **Clear Results** button.
  - Includes sidebar navigation for **Dashboard**, **Resume Analysis**, **Interview Preparation**, and **About**.

---

## 3. Screenshots

> _Placeholder section — add your own captured screenshots before publishing._

- **[Screenshot Placeholder 1]**: _Dashboard — Resume PDF Upload & Target Job Description Intake_
- **[Screenshot Placeholder 2]**: _Match Score Dashboard, Circular Progress Ring & Analytics Cards_
- **[Screenshot Placeholder 3]**: _Skills Assessment, Strengths, Weaknesses & Improvement Suggestions_
- **[Screenshot Placeholder 4]**: _Interview Preparation — Five Tailored Questions & Copy Block_

---

## 4. Tech Stack

| Category | Technology |
| --- | --- |
| **Language** | Python |
| **Web Framework** | Streamlit (`streamlit==1.67.0`) |
| **PDF Processing** | PyMuPDF (`pymupdf==1.28.2`) |
| **AI SDK & Models** | Google GenAI SDK (`google-genai==3.6.1`), `gemini-3.8-flash`, `gemini-3.5-flash-lite` |
| **Data Validation** | Pydantic (`pydantic==2.14.4`) |
| **Environment Config** | python-dotenv (`python-dotenv==1.2.4`) |
| **Testing** | pytest (`pytest==9.2.0` in `requirements-dev.txt`) |

---

## 5. Project Structure

```text
Resume_Checker/
├── .streamlit/
│   └── config.toml             # Light ATS theme and Inter font configuration
├── tests/
│   ├── conftest.py             # Shared pytest fixtures (in-memory PDF & API helpers)
│   ├── test_app_flow.py        # Streamlit UI flow, persistence, and navigation tests
│   ├── test_job_matcher.py     # Keyword matching, retry/fallback, timeout & schema tests
│   └── test_resume_parser.py   # PyMuPDF parsing and error-handling tests
├── .env                        # Local environment variables (ignored by Git; do not commit)
├── .gitignore                  # Git ignore rules for venv, .env, secrets, and caches
├── app.py                      # Streamlit ATS-style dashboard UI
├── job_matcher.py              # Keyword matcher & Gemini API integration with retries/fallback
├── resume_parser.py            # PyMuPDF PDF text extraction and validation
├── requirements.txt            # Runtime Python dependencies
├── requirements-dev.txt        # Development and testing dependencies (pytest)
└── README.md                   # Project documentation
```

---

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or higher recommended
- A Google Gemini API key from Google AI Studio

### Setup Steps

1. **Navigate to the project directory**:
   ```powershell
   cd Resume_Checker
   ```

2. **Create and activate a virtual environment**:

   **Windows (PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install runtime dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* **Install development/testing dependencies**:
   ```bash
   pip install -r requirements-dev.txt
   ```

---

## 7. Gemini API Key Configuration

The application reads `GEMINI_API_KEY` from the process environment (`os.getenv("GEMINI_API_KEY")`), falling back to the root `.env` file via `python-dotenv` (`override=False`, so OS/container environment variables are never overwritten).

### Option A: Local Development using `.env`

Create or update the `.env` file in the project root directory (already listed in `.gitignore`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Replace `your_gemini_api_key_here` with your actual Gemini API key. Never commit `.env` to version control.

### Option B: Streamlit Secrets (Local `.streamlit/secrets.toml` or Streamlit Community Cloud)

Streamlit automatically exposes top-level entries in **Secrets** as environment variables, which are picked up by `os.getenv("GEMINI_API_KEY")`.

For local testing with Streamlit Secrets, create `.streamlit/secrets.toml` (also ignored by `.gitignore`):

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```

> **Security Reminder:** Never hardcode API keys in source files or share `.env` / `.streamlit/secrets.toml` publicly.

---

## 8. How to Run Locally

With your virtual environment activated and `GEMINI_API_KEY` configured:

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) that you can open in your browser.

---

## 9. Running Tests

The automated test suite uses `pytest` with in-memory PyMuPDF documents and mocked Gemini SDK responses (no live API calls or external network access required).

1. Ensure dev dependencies are installed:
   ```bash
   pip install -r requirements-dev.txt
   ```
2. Run the full test suite:
   ```bash
   python -m pytest -v
   ```

---

## 10. Deployment using Streamlit Community Cloud

1. Push your project repository to GitHub (verify that `.env`, `.streamlit/secrets.toml`, and `venv/` are excluded via `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app** (or **New app**).
3. Select your repository, branch, and set **Main file path** to:
   ```text
   app.py
   ```
4. Open **Advanced settings → Secrets** and add your Gemini API key:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
5. Click **Deploy**. Streamlit Community Cloud will install the packages from `requirements.txt` and start the application.

---

## 11. Future Enhancements

- **ATS Formatting & Compatibility Audit**: Implement genuine layout, section-header, and parser-readability checks to replace the current `"Not evaluated"` placeholder.
- **Exportable Screening Reports**: Download the structured analysis and interview questions as Markdown or PDF.
- **OCR Support for Scanned PDFs**: Optional OCR fallback for image-based resumes when selectable text is absent.
- **Multi-Job Comparison**: Compare one resume against multiple saved job descriptions side by side.
