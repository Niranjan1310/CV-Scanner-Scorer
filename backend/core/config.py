import os
from pathlib import Path


try:
    from dotenv import load_dotenv
    # Check both workspace root and backend folder for .env
    _root_env = Path(__file__).resolve().parents[2] / '.env'
    _backend_env = Path(__file__).resolve().parents[1] / '.env'
    if _backend_env.exists():
        load_dotenv(_backend_env)
    if _root_env.exists():
        load_dotenv(_root_env)
except ImportError:
    pass

#api metadata
APP_TITLE='ATS RESUME ANALYZER API'
APP_VERSION='1.0.0'
APP_DESCRIPTION='analyse resumes against job description using nlp + ml'

ALLOWED_ORIGINS = [
    'http://localhost:8501',
    'http://127.0.0.1:8501',
    'http://localhost:3000',
    'https://appapppy-ktwxupi73vqhjzweksze9d.streamlit.app/'
]  

#file 
MAX_FILE_SIZE_MB=5
MAX_FILE_SIZE_BYTES=MAX_FILE_SIZE_MB*1024*1024

#Supported MIME types and their short names
SUPPORTED_MIME_TYPES = {
    'application/pdf': 'pdf',
    'application/msword': 'doc',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
}

SUPPORTED_EXTENSIONS = {'.pdf', '.doc', '.docx'}

SPACY_MODEL_PRIMARY="en_core_web_md" #better accuracy
SPACY_MODEL_SECONDARY="en_core_web_sm" 

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_FINETUNED_CANDIDATES = (
    _PROJECT_ROOT / "models" / "finetuned-bert",
    _PROJECT_ROOT / "jupyter notebooks" / "models" / "finetuned-bert",
)
_DEFAULT_EMBEDDER = next(
    (str(p) for p in _FINETUNED_CANDIDATES if (p / "modules.json").exists()),
    "all-MiniLM-L6-v2",
)
SENTENCE_TRANSFORMER_MODEL = os.getenv("SENTENCE_TRANSFORMER_MODEL") or _DEFAULT_EMBEDDER

# Score component weights — this is business logic treated as config
SCORE_WEIGHTS = {
    "formatting": 20, "keywords": 25, "content": 25,
    "skill_validation": 15, "ats_compatibility": 15,
}

JD_KEYWORD_WEIGHT=0.6
JD_SEMANTIC_WEIGHT=0.4

SUPABASE_URL       = os.getenv('SUPABASE_URL', '')
SUPABASE_KEY       = os.getenv('SUPABASE_KEY') or os.getenv('SUPABASE_SECRET_KEY') or os.getenv('SUPABASE_PUBLISHABLE_KEY') or ''       
SUPABASE_ANON_KEY  = os.getenv('SUPABASE_ANON_KEY') or os.getenv('SUPABASE_PUBLISHABLE_KEY') or ''   
SUPABASE_JWT_SECRET= os.getenv('SUPABASE_JWT_SECRET', '')   
GROQ_API_KEY       = os.getenv('GROQ_API_KEY', '')
GROQ_MODEL         = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')