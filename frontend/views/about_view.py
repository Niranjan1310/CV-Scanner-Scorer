"""
About & Architecture View (Tab 3)
"""

import streamlit as st


def render_about_view():
    st.markdown("## 🧠 How the Scoring Pipeline Works")
    st.markdown(
        """
        This system evaluates resumes through a multi-model hybrid architecture:
        
        ### 1. Ingestion & Preprocessing
        * Validates file type and MIME magic bytes to ensure clean PDF/DOCX inputs.
        * Robust fallback parsing via **pdfplumber** and **PyPDF2** extracts selectable text and embedded hyperlink annotations.
        
        ### 2. High-Speed Extraction with Groq Llama 3
        * The raw text is passed to **Llama 3.3 70B Versatile** via the Groq Cloud API.
        * Extracts structured JSON: contact info, skills array, experience with calculated durations, action verbs, and achievements.
        
        ### 3. The 5 ATS Scoring Pillars
        * **Keywords (25 pts):** Volume of relevant industry terms and fuzzy match against target Job Descriptions.
        * **Content Quality (25 pts):** Presence of strong action verbs and quantifiable impact metrics (e.g. percentages, dollar amounts, scale).
        * **Formatting (20 pts):** Essential section headers (Experience, Education, Projects) and bulleted structure.
        * **Skill Validation (15 pts):** Cross-verifies listed skills against projects using Sentence-BERT embeddings.
        * **ATS Compatibility (15 pts):** Penalizes privacy hazards (street addresses, zip codes) and non-standard tables/characters.
        
        ### 4. Semantic Similarity via Sentence Transformers
        * Uses the **all-MiniLM-L6-v2** model to compute cosine similarity between resume embeddings and job descriptions.
        """
    )

