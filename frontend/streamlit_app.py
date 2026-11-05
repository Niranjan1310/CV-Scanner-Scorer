"""
AI ATS Resume Scorer - Streamlit Frontend Application
Entrypoint: streamlit_app.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure project root is in sys.path regardless of execution directory
_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Load .env from root or parent directory
_root_env = Path(_project_root) / '.env'
if _root_env.exists():
    load_dotenv(_root_env)
else:
    load_dotenv()

import streamlit as st

from frontend.assets.styles import CUSTOM_CSS
from frontend.services.api_client import ATSApiClient
from frontend.services.auth import sign_in_with_password, sign_up_with_password
from frontend.views.scorer_view import render_scorer_view
from frontend.views.history_view import render_history_view
from frontend.views.about_view import render_about_view

# Streamlit Page Config
st.set_page_config(
    page_title="AI ATS Resume Scorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Global Design Styles
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Session State Initialization
if "token" not in st.session_state:
    st.session_state.token = "dev-guest-token"
if "user_email" not in st.session_state:
    st.session_state.user_email = "guest@ats-scorer.local"
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

# Initialize API Client
api_url = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")
client = ATSApiClient(base_url=api_url)

# =========================================================================
# Sidebar
# =========================================================================
with st.sidebar:
    st.markdown('<div class="hero-badge">⚡ AI-POWERED PLATFORM</div>', unsafe_allow_html=True)
    st.title("ATS Scorer")
    st.caption("Real-time NLP + Groq Llama 3 + Sentence Transformers")

    st.markdown("---")

    # Backend Liveness Check
    health = client.check_health()
    if health.get("status") == "healthy":
        st.markdown(
            '<div style="color: #34d399; font-size: 0.88rem; font-weight: 600;">'
            '<span class="status-indicator dot-green"></span>Backend Online'
            '</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"NLP: {'Loaded' if health.get('nlp_loaded') else 'Off'} | "
            f"Embedder: {'Loaded' if health.get('embedder_loaded') else 'Off'}"
        )
    else:
        st.markdown(
            '<div style="color: #f87171; font-size: 0.88rem; font-weight: 600;">'
            '<span class="status-indicator dot-red"></span>Backend Offline'
            '</div>',
            unsafe_allow_html=True,
        )
        st.caption("Ensure `uvicorn backend.main:app` is running on port 8000")

    st.markdown("---")

    # Authentication / User Profile
    st.subheader("👤 User Profile")
    if st.session_state.token and st.session_state.token != "dev-guest-token":
        st.success(f"Signed in: {st.session_state.user_email}")
        if st.button("Sign Out", use_container_width=True):
            st.session_state.token = "dev-guest-token"
            st.session_state.user_email = "guest@ats-scorer.local"
            st.rerun()
    else:
        st.info("Operating in **Demo / Guest Mode**.")
        with st.expander("🔑 Sign in with Supabase"):
            auth_email = st.text_input("Email", key="auth_email")
            auth_pass = st.text_input("Password", type="password", key="auth_pass")
            col_l, col_r = st.columns(2)
            if col_l.button("Login", use_container_width=True):
                res = sign_in_with_password(auth_email, auth_pass)
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.session_state.token = res["token"]
                    st.session_state.user_email = res["email"]
                    st.success("Signed in successfully!")
                    st.rerun()
            if col_r.button("Sign Up", use_container_width=True):
                res = sign_up_with_password(auth_email, auth_pass)
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.success("Account created! Check email if confirmation is required.")

    st.markdown("---")
    st.caption("v2.0 • Hybrid NLP & Semantic Engine")


# =========================================================================
# Main Navigation Tabs
# =========================================================================
tab_scorer, tab_history, tab_about = st.tabs([
    "🎯 Resume Scorer",
    "📜 Analysis History",
    "ℹ️ How It Works",
])

with tab_scorer:
    render_scorer_view(client)

with tab_history:
    render_history_view(client)

with tab_about:
    render_about_view()

