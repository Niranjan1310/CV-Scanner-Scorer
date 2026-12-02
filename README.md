# 🎯 ATS Resume Scanner & Scorer

An intelligent, full-stack **ATS (Applicant Tracking System) Resume Analyzer & Agentic Optimizer** built with **FastAPI, Streamlit, spaCy, Sentence Transformers, Groq LLMs, RapidFuzz, and Supabase**.

Upload a PDF or DOC/DOCX resume, optionally provide a job description, and receive an ATS score, keyword matching, semantic similarity, skills validation, actionable feedback, and an exportable PDF report—plus an autonomous **Multi-Agent Reflection Loop** (`Planner -> Rewriter <-> Fact-Check Critic -> Re-Scorer`) with anti-hallucination guardrails and Human-in-the-Loop (HITL) skill verification.

---

## ✨ Features

### Core Resume Analysis & Hybrid NLP Scoring
* **Multi-Format Extraction & Link Recovery:** Validates MIME magic bytes (`python-magic`), extracts PDF text via `pdfplumber` with automatic `PyPDF2` fallback, parses DOCX paragraphs & tables, and recovers embedded hyperlinks (`/Annots` URIs & DOCX relationships).
* **Structured LLM Parsing with Dynamic Model Routing:** Uses Groq Chat Completions (`openai/gpt-oss-20b` default, configurable via `GROQ_MODEL`) to convert unstructured resumes and JDs into validated JSON. Includes live `client.models.list()` model discovery, automatic fallback across model deprecations or rate limits, reasoning/fence stripping, and JSON retry recovery.
* **5-Pillar Deterministic ATS Score (`0–100`):**
  * **Keywords (`25%`):** Resume keyword/skill richness and JD overlap.
  * **Content Quality (`25%`):** Strong action verbs and quantified achievements (`%`, `$`, scale metrics).
  * **Formatting (`20%`):** Core section completeness (`Experience`, `Education`, `Projects`, `Summary`, `Skills`) and bullet structure.
  * **Skill Validation (`15%`):** Cross-verifies claimed skills against project and experience descriptions using `SentenceTransformer` cosine similarity (`threshold = 0.6`).
  * **ATS Compatibility (`15%`):** Penalizes table/box artifacts and privacy hazards (street addresses, ZIP codes).
* **Hybrid Job Description Alignment (`60 / 40`):** Combines canonical alias-normalized fuzzy matching (`60%` via `RapidFuzz` + `SKILL_ALIASES`, e.g., `k8s` → `kubernetes`) with Sentence-BERT embeddings (`all-MiniLM-L6-v2` by default, `40%`), plus `spaCy` skills-gap detection (with n-gram fallback when statistical models are absent).
* **Diagnostics, PDF Reports & Cloud Persistence:** Prioritized feedback cards with rewrite examples, `Jinja2` + `WeasyPrint` PDF report export, Supabase authentication (`ES256`/`RS256` JWKS or `HS256` JWT + local Demo/Guest mode), and per-user analysis history.

### Agentic AI Optimization & Reflection Loop (`backend/agents/`)
Beyond single-pass scoring, the platform runs a **stateful cyclic workflow** via `POST /api/v1/optimize-resume`:
* **Diagnostic `PlannerAgent` (Groq Function Calling):** Uses native tool calling (`inspect_pillar_breakdown`, `inspect_jd_skill_gaps`, `inspect_candidate_evidence`) plus historical Supabase insights to prioritize weak pillars and generate up to 3 targeted clarifying questions.
* **`RewriterAgent`:** Rewrites the professional summary, experience bullets, and project descriptions using stronger action verbs and verified skills aligned to the target JD.
* **`FactCheckCriticAgent` (Anti-Hallucination Guardrail):** Runs deterministic numeric/metric grounding (`verify_factual_grounding`) alongside an LLM truthfulness audit against the original resume and user clarifications. Any fabricated percentage, dollar figure, or unverified claim is rejected and routed back to the Rewriter with critique notes.
* **Deterministic `ReScorerNode`:** Re-renders ATS-safe resume text and re-runs `ats_scorer` + `jd_matcher` after each cycle, stopping once `target_score` is reached, scores plateau, or `max_iterations` completes.
* **Human-in-the-Loop (HITL) Skill Verification:** Interactive Streamlit clarification form lets candidates confirm genuine missing skills before re-running optimization.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    UI["Streamlit Frontend (frontend/streamlit_app.py)"] -->|POST /api/v1/analyze-resume| API["FastAPI Backend (backend/main.py)"]
    UI -->|POST /api/v1/optimize-resume| API
    UI -->|GET/DELETE /api/v1/history| DB["Supabase PostgreSQL & Auth"]

    subgraph Analysis["1. Analysis & Scoring Pipeline (backend/services/)"]
        API --> RP["resume_parser.py (pdfplumber + PyPDF2 + DOCX + Links)"]
        RP --> GP["groq_parser.py (Dynamic Model Discovery + JSON Retry)"]
        GP --> SC["ats_scorer.py & jd_matcher.py (5 Pillars + Sentence-BERT + spaCy + RapidFuzz)"]
        SC --> FB["feedback_engine.py & pdf_export.py (Diagnostic Cards & WeasyPrint PDF)"]
    end

    subgraph Agents["2. Agentic Reflection Graph (backend/agents/)"]
        API --> BASE["BaselineEvaluator Node"]
        BASE --> PLAN["PlannerAgent (Groq Tool Calling)"]
        PLAN --> TOOLS["Tools: Pillar Gaps / JD Gaps / Evidence / History"]
        TOOLS --> PLAN
        PLAN --> REW["RewriterAgent"]
        REW --> CRITIC["FactCheckCriticAgent (Numeric Grounding + LLM Audit)"]
        CRITIC -->|Rejected: Send Critique Back| REW
        CRITIC -->|Approved| RESCORE["ReScorerNode (Deterministic Re-Evaluation)"]
        RESCORE -->|Score < Target & Cycles Left| PLAN
        RESCORE -->|Target Met / Max Cycles| OUT["Before vs. After Score + Trajectory + Trace"]
    end
```

### Analysis & Optimization Flow
1. The Streamlit frontend uploads a resume and optional job description.
2. FastAPI validates MIME type, extracts text/hyperlinks, and parses structured JSON via Groq.
3. Preloaded `spaCy` and `SentenceTransformer` models evaluate 5 scoring pillars, skill validation, and JD alignment.
4. Feedback, recommendations, and optional Supabase history are saved and rendered with one-click PDF export.
5. Launching the **Multi-Agent Optimizer** runs `BaselineEvaluator -> PlannerAgent -> RewriterAgent <-> FactCheckCriticAgent -> ReScorerNode` and displays Before/After deltas, reasoning trace, `.txt` export, and HITL verification prompts.

---

## 📁 Project Structure

```text
CV-Scanner-Scorer/
├── backend/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── optimizer_graph.py      # Stateful cyclic Planner -> Rewriter <-> Critic -> ReScorer graph
│   │   ├── state.py                # AgentState and AgentStepLog TypedDict schemas
│   │   └── tools.py                # Scorer wrappers, numeric grounding checks & Groq tool schemas
│   ├── api/
│   │   ├── auth.py                 # Bearer token and Supabase JWT/JWKS verification
│   │   └── routes.py               # /analyze-resume, /optimize-resume, /history, /health & /generate-pdf
│   ├── core/
│   │   └── config.py               # Environment variables, model defaults & scoring configuration
│   ├── database/
│   │   └── supabase_db.py          # Async httpx persistence for Supabase analyses table
│   ├── models/
│   │   └── schemas.py              # Pydantic request and response schemas
│   ├── services/
│   │   ├── ats_scorer.py           # 5-pillar ATS and component score calculation
│   │   ├── feedback_engine.py      # Detailed resume feedback
│   │   ├── groq_parser.py          # Groq dynamic model discovery, JSON retry & tool-calling helpers
│   │   ├── jd_matcher.py           # Job-description keyword and semantic matching
│   │   ├── pdf_export.py           # HTML-to-PDF conversion (WeasyPrint with OS fallback)
│   │   ├── recommendation_engine.py# Prioritized recommendations and improvement actions
│   │   ├── report_generator.py     # Jinja2 HTML report generation
│   │   ├── resume_analyzer.py      # End-to-end analysis orchestration
│   │   └── resume_parser.py        # PDF/DOC/DOCX text and hyperlink extraction
│   ├── templates/                  # Jinja2 HTML report templates
│   ├── utils/                      # File, skill alias normalization & fuzzy matching helpers
│   └── main.py                     # FastAPI app entry point & lifespan model preloading
├── frontend/
│   ├── assets/styles.py            # Custom dark-theme CSS
│   ├── components/
│   │   ├── agent_panel.py          # Multi-agent trace, Before/After diff & HITL clarification UI
│   │   ├── issue_cards.py          # Strengths, diagnostic cards, skill matrix & JD alignment UI
│   │   ├── score_gauge.py          # Hero score gauge & 5-pillar progress bars
│   │   └── styles.py
│   ├── services/
│   │   ├── api_client.py           # FastAPI HTTP client
│   │   └── auth.py                 # Supabase sign-in/sign-up helpers
│   ├── views/
│   │   ├── about_view.py           # Architecture & agentic pipeline overview tab
│   │   ├── history_view.py         # Past evaluations & PDF export tab
│   │   └── scorer_view.py          # Main Resume Scorer + Agentic Optimizer view
│   └── streamlit_app.py            # Streamlit application entry point
├── jupyter notebooks/
│   ├── 01_EDA_and_DATA_prep.ipynb  # Cleaned 320 raw rows -> 266 valid resume-JD pairs
│   ├── 02_BERT_EMBEDDINGS.ipynb    # Zero-shot all-mpnet-base-v2 evaluation (0.1430 MAE)
│   └── 03_BERT_FINETUNEipynb.ipynb # Fine-tuned all-mpnet-base-v2 (test MAE: 0.1562 -> 0.0468, -70.0%)
├── tests/
│   ├── test_agents.py              # Grounding, cyclic Critic rejection/retry & API contract tests
│   └── test_basic.py               # Skill normalization, fuzzy matching & scoring unit tests
├── requirements.txt                # Backend and frontend dependencies
└── README.md
```

---

## 📋 Requirements & Installation

* Python 3.10 or newer
* `pip`
* A Groq API key (`gsk_...`) for LLM parsing and agentic optimization
* *(Optional)* A Supabase project for authentication and persistent analysis history
* *(Optional on Linux for PDF export)* WeasyPrint system libraries:
  ```bash
  # Debian/Ubuntu
  sudo apt install -y libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libffi-dev

  # Fedora
  sudo dnf install -y cairo pango gdk-pixbuf2 libffi
  ```

### Setup

```bash
git clone https://github.com/Niranjan1310/CV-Scanner-Scorer.git
cd CV-Scanner-Scorer

python -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows PowerShell: .\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_md
```
*(The backend automatically falls back to `en_core_web_sm` or `spacy.blank('en')` with n-gram matching if `en_core_web_md` is unavailable.)*

---

## 🔐 Environment Variables

Create a `.env` file in the project root (ignored by `.gitignore` — never commit secrets):

```env
# Required for Groq-powered parsing & agentic optimization
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

# Optional — Supabase authentication & history persistence
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your_supabase_anon_key
SUPABASE_KEY=your_supabase_secret_or_service_key
SUPABASE_JWT_SECRET=your_supabase_jwt_secret

# Optional frontend/backend configuration
BACKEND_API_URL=http://127.0.0.1:8000
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2
```

### Optional Supabase Table Schema
Run in the Supabase SQL Editor if enabling cloud history persistence:
```sql
create table if not exists public.analyses (
  id uuid primary key default gen_random_uuid(),
  user_id text not null,
  filename text not null,
  ats_score double precision default 0,
  keyword_match double precision default 0,
  missing_keywords jsonb default '[]'::jsonb,
  created_at timestamptz default now(),
  analysis_result jsonb default '{}'::jsonb
);
```

---

## 🚀 Running the Application

Start the backend and frontend in **two separate terminals** from the repository root:

**Terminal 1 — FastAPI Backend (Port `8000`):**
```powershell
.\venv\Scripts\python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
* Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Terminal 2 — Streamlit Frontend (Port `8501`):**
```powershell
.\venv\Scripts\python -m streamlit run frontend/streamlit_app.py
```
* Web App: [http://localhost:8501](http://localhost:8501)

> **Guest Mode:** The frontend starts in local guest/demo mode (`dev-guest-token`). Authenticated history sync requires a configured Supabase project and sign-in.

---

## 🔌 API Endpoints

All application endpoints use the `/api/v1` prefix:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Check API, `spaCy`, and `SentenceTransformer` readiness |
| `POST` | `/api/v1/analyze-resume` | Analyze a PDF or DOCX resume (max 5 MB) with optional JD |
| `POST` | `/api/v1/optimize-resume` | Run the cyclic multi-agent optimization & verification loop |
| `GET` | `/api/v1/history` | Get the authenticated user's saved analyses |
| `DELETE` | `/api/v1/history/{analysis_id}` | Delete one saved analysis |
| `POST` | `/api/v1/generate-pdf` | Generate a combined PDF report from an analysis response |
| `GET` | `/api/v1/history/{analysis_id}/pdf` | Generate a PDF report for a saved analysis |

Protected endpoints expect `Authorization: Bearer <supabase_access_token>` (or `dev-guest-token` locally).

---

## 📊 Scoring Model & Notebooks

| Category | Weight |
| :--- | ---: |
| Formatting | 20% |
| Keywords | 25% |
| Content | 25% |
| Skill Validation | 15% |
| ATS Compatibility | 15% |

When a job description is provided, JD matching combines fuzzy keyword matching (`60%`) and semantic similarity (`40%`).

**Notebook Experiments (`jupyter notebooks/`):**
* `01_EDA_and_DATA_prep.ipynb` — cleaned 320 raw rows into 266 validated resume–JD pairs
* `02_BERT_EMBEDDINGS.ipynb` — baseline zero-shot `all-mpnet-base-v2` evaluation (`0.1430` MAE, `0.1692` RMSE)
* `03_BERT_FINETUNEipynb.ipynb` — fine-tuned `all-mpnet-base-v2` over 10 epochs (`186` train / `40` val / `40` test), reducing test MAE from `0.1562` to `0.0468` (**70.0% improvement**)

---

## ✅ Testing

Run the unit test suite from the repository root:

```powershell
.\venv\Scripts\python -m unittest discover -s tests -p "test_*.py" -v
```
*(Agent graph tests in `tests/test_agents.py` mock Groq LLM calls and embeddings to verify deterministic grounding checks, Critic rejection/retry loops, and FastAPI route contracts offline.)*

---

## 🔧 Troubleshooting

* **Frontend shows "Backend Offline":** Ensure Terminal 1 running `uvicorn backend.main:app` on port `8000` is still active and finished loading models.
* **PDF export fails on Windows/Linux:** Install the WeasyPrint GTK/Pango/Cairo system libraries; analysis and agent optimization continue working even if PDF export libraries are absent.
* **Supabase authentication fails:** Check `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `SUPABASE_JWT_SECRET`, or use the default Demo/Guest mode locally.

---

## 📄 License

Add your preferred license (e.g., MIT) before distributing the application.
