# AI ATS Resume Scorer & Analyzer

An intelligent, full-stack Applicant Tracking System (ATS) resume analyzer. Upload a PDF or DOC/DOCX resume, optionally provide a job description, and receive an ATS score, keyword matching, semantic similarity, skills validation, actionable feedback, and an exportable PDF report.

The application combines **FastAPI**, **Streamlit**, **spaCy**, **Sentence Transformers**, **Groq**, and **Supabase** in a hybrid NLP and semantic-analysis pipeline.

## Features

- Resume parsing for PDF, DOC, and DOCX files
- ATS compatibility and formatting analysis
- Keyword extraction and fuzzy skill matching
- Job-description matching with keyword and semantic similarity scores
- Sentence-BERT embeddings using `all-MiniLM-L6-v2` by default
- spaCy-based NLP processing
- AI-generated feedback and recommendations through Groq
- Skill validation and resume improvement suggestions
- Supabase authentication and per-user analysis history
- PDF report generation
- Streamlit dashboard with scorer, history, and explanation views
- FastAPI Swagger documentation at `/docs`
- Guest/demo mode for local development

## Architecture

```text
                         +----------------------+
                         |       Frontend  
                         |       frontend/            |
                         +----------+-----------+
                                    |
                          HTTP / REST API
                                    |
                         +----------v-----------+
                         |   FastAPI Backend    |
                         |   backend/           |
                         +----------+-----------+
                                    |
        +---------------------------+----------------------------+
        |                           |                            |
+-------v--------+       +----------v----------+       +---------v---------+
| Resume Parser  |       | NLP / ML Services   |       | External Services |
| PDF/DOC/DOCX   |       | spaCy + SBERT       |       | Groq + Supabase   |
+----------------+       +---------------------+       +-------------------+
                                    |
                         +----------v-----------+
                         | Score, feedback, PDF |
                         | report, history      |
                         +----------------------+
```

### Analysis flow

1. The frontend uploads a resume and optional job description.
2. The API validates and extracts text from the resume.
3. spaCy and Sentence Transformers process the extracted content.
4. Scoring services calculate formatting, keyword, content, skill-validation, and ATS-compatibility scores.
5. The job-description matcher calculates matched keywords, missing keywords, skill gaps, and semantic similarity.
6. Feedback and recommendations are generated, then the result can be saved to Supabase.
7. The frontend displays the analysis and can request a PDF report.

## Project Structure

```text
CV-Scanner-Scorer/
├── backend/
│   ├── api/
│   │   ├── auth.py                 # Bearer token and Supabase JWT verification
│   │   └── routes.py               # Analysis, history, health, and PDF endpoints
│   ├── core/
│   │   └── config.py               # Environment variables and scoring configuration
│   ├── database/
│   │   └── supabase_db.py          # Supabase persistence for analysis history
│   ├── models/
│   │   └── schemas.py              # Pydantic request and response schemas
│   ├── services/
│   │   ├── ats_scorer.py           # ATS and component score calculation
│   │   ├── feedback_engine.py      # Detailed resume feedback
│   │   ├── groq_parser.py          # Groq-powered structured extraction/feedback
│   │   ├── jd_matcher.py           # Job-description keyword and semantic matching
│   │   ├── pdf_export.py            # HTML-to-PDF conversion
│   │   ├── recommendation_engine.py# Recommendations and improvement actions
│   │   ├── report_generator.py      # HTML report generation
│   │   ├── resume_analyzer.py      # End-to-end analysis orchestration
│   │   └── resume_parser.py        # PDF/DOC/DOCX text extraction
│   ├── templates/                  # Report templates
│   ├── utils/                      # File, matching, and validation helpers
│   └── main.py                     # FastAPI application entry point
├── frontend/
│   ├── components/                 # Reusable UI components and styles
│   ├── services/
│   │   ├── api_client.py           # FastAPI client
│   │   └── auth.py                 # Supabase sign-in/sign-up helpers
│   ├── views/                      # Scorer, history, and about views
│   └── streamlit_app.py            # Streamlit application entry point
├── jupyter notebooks/              # EDA, embeddings, and fine-tuning experiments
├── tests/
│   └── test_basic.py               # Core scoring and matching tests
├── requirements.txt                # Backend and frontend dependencies
└── README.md
```

## Requirements

- Python 3.10 or newer
- pip
- A Supabase project for authentication and persistent history
- A Groq API key for Groq-powered parsing/feedback
- System libraries required by WeasyPrint for PDF export

For Debian/Ubuntu:

```bash
sudo apt install -y libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libffi-dev
```

For Fedora:

```bash
sudo dnf install -y cairo pango gdk-pixbuf2 libffi
```

## Installation

```bash
git clone https://github.com/Niranjan1310/CV-Scanner-Scorer.git
cd CV-Scanner-Scorer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

The backend uses `en_core_web_sm` as a fallback if the medium spaCy model is unavailable.

## Environment Variables

Create a `.env` file in the project root. Do not commit it; `.env` files are ignored by Git.

```env
# Required for Groq-powered analysis feedback
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

# Supabase authentication and history persistence
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your_supabase_anon_key
SUPABASE_JWT_SECRET=your_supabase_jwt_secret

# Optional frontend/backend configuration
BACKEND_API_URL=http://127.0.0.1:8000
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2
```

`SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_KEY`, or `SUPABASE_SECRET_KEY` may also be used where supported by the application. Keep secret keys server-side and never expose them in the frontend or repository.

## Running the Application

Start the FastAPI backend from the repository root:

```bash
source .venv/bin/activate
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, start the Streamlit frontend:

```bash
source .venv/bin/activate
streamlit run frontend/streamlit_app.py
```

Open the frontend at [http://localhost:8501](http://localhost:8501).

The API is available at [http://127.0.0.1:8000](http://127.0.0.1:8000), with interactive documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Guest mode

The frontend starts in guest/demo mode using `dev-guest-token`. This is intended for local development. Authenticated history requires a configured Supabase project and a signed-in user.

## API Endpoints

All application endpoints use the `/api/v1` prefix.

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/v1/analyze-resume` | Analyze a PDF, DOC, or DOCX resume with an optional job description |
| `GET` | `/api/v1/health` | Check API and NLP model readiness |
| `GET` | `/api/v1/history` | Get the authenticated user's saved analyses |
| `DELETE` | `/api/v1/history/{analysis_id}` | Delete one saved analysis |
| `POST` | `/api/v1/generate-pdf` | Generate a PDF report from an analysis response |
| `GET` | `/api/v1/history/{analysis_id}/pdf` | Generate a PDF report for a saved analysis |

The analysis upload expects multipart form data:

- `resume`: required resume file, maximum 5 MB
- `job_description`: optional job-description text

Protected endpoints expect:

```http
Authorization: Bearer <supabase_access_token>
```

## Scoring Model

The overall score is composed of the following weighted categories:

| Category | Weight |
| --- | ---: |
| Formatting | 20% |
| Keywords | 25% |
| Content | 25% |
| Skill validation | 15% |
| ATS compatibility | 15% |

When a job description is provided, job matching combines keyword matching (60%) and semantic similarity (40%).

## Testing

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Notebooks

The `jupyter notebooks/` directory contains exploratory and modeling work:

- `01_EDA_and_DATA_prep.ipynb` - exploratory data analysis and preparation
- `02_BERT_EMBEDDINGS.ipynb` - Sentence-BERT embedding experiments
- `03_BERT_FINETUNEipynb.ipynb` - BERT fine-tuning experiments

To use them locally:

```bash
pip install jupyter
jupyter notebook
```

## Troubleshooting

### The API does not start

Confirm that the spaCy model is installed and that all dependencies are available:

```bash
python -m spacy download en_core_web_md
pip install -r requirements.txt
```

### The frontend shows “Backend Offline”

Start the backend on port `8000`, or set `BACKEND_API_URL` to the URL where the backend is running.

### PDF export fails on Linux

Install the WeasyPrint system libraries listed in the Requirements section, then restart the backend.

### Supabase authentication fails

Check `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and the backend JWT configuration. For local guest testing, use the default demo mode instead of signing in.

## License

Add the project license here before distributing the application.
