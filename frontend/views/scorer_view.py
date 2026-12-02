"""
Resume Scorer View (Tab 1)
"""

import streamlit as st
from frontend.components.agent_panel import render_agent_optimizer_section
from frontend.components.score_gauge import render_overall_score, render_component_breakdown
from frontend.components.issue_cards import (
    render_strengths,
    render_issue_details,
    render_recommendations,
    render_skill_validation_matrix,
    render_jd_comparison,
)

SAMPLE_JDS = {
    "Custom / Paste Your Own": "",
    "Full-Stack Python & React Engineer": (
        "We are looking for a Senior Full Stack Software Engineer proficient in Python, FastAPI, React, "
        "PostgreSQL, Docker, and AWS. Must have experience building scalable REST APIs, microservices, "
        "and implementing responsive web UIs with TypeScript. Bonus points for CI/CD pipeline automation, "
        "Kubernetes, and Redis caching."
    ),
    "Machine Learning & NLP Specialist": (
        "Seeking an applied ML/NLP Engineer with 3+ years experience in PyTorch, Hugging Face Transformers, "
        "spaCy, and Vector Databases (Pinecone/Milvus). Responsibilities include deploying fine-tuned LLMs "
        "using FastAPI, optimizing embedding similarity search, and building production data pipelines."
    ),
    "DevOps & Cloud Infrastructure Engineer": (
        "Seeking a DevOps Engineer with deep expertise in Terraform, Kubernetes, Docker, AWS (EC2, S3, RDS), "
        "and GitHub Actions CI/CD pipelines. Strong scripting background in Python or Bash required."
    ),
}


def render_scorer_view(client):
    st.markdown("## Optimize Your Resume for ATS Screening")
    st.markdown(
        "Upload your resume to check against hiring filters, detect missing skills, and calculate deep semantic alignment."
    )

    col_upload, col_jd = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown("#### 1. Upload Resume")
        uploaded_file = st.file_uploader(
            "Select Resume Document (PDF or DOCX, max 5 MB)",
            type=["pdf", "docx"],
            help="Your resume will be parsed for structure, skills, and metrics.",
        )
        if uploaded_file:
            st.success(f"📄 Loaded: `{uploaded_file.name}` ({uploaded_file.size / 1024:.1f} KB)")

    with col_jd:
        st.markdown("#### 2. Target Job Description (Optional)")
        selected_sample = st.selectbox(
            "Choose a template or write your own:",
            list(SAMPLE_JDS.keys()),
        )
        default_text = SAMPLE_JDS[selected_sample]
        jd_input = st.text_area(
            "Job Description Text",
            value=default_text,
            height=150,
            placeholder="Paste the target job description here to check keyword overlap and skills gap...",
        )

    # Analyze Button
    st.markdown("")
    analyze_btn = st.button("⚡ Run Full ATS Analysis", type="primary", use_container_width=True)

    if analyze_btn:
        if not uploaded_file:
            st.warning("Please upload a resume file (PDF or DOCX) to begin analysis.")
        else:
            with st.spinner("Analyzing resume structure, extracting skills with Groq Llama 3, and computing embeddings..."):
                try:
                    file_bytes = uploaded_file.getvalue()
                    result = client.analyze_resume(
                        file_bytes=file_bytes,
                        filename=uploaded_file.name,
                        job_description=jd_input.strip(),
                        token=st.session_state.token,
                    )
                    st.session_state.analysis_result = result
                    st.session_state.generated_pdf_bytes = None
                    st.session_state.optimization_result = None
                    st.session_state.user_clarifications = {}
                    st.success("Analysis complete!")
                except Exception as exc:
                    st.error(f"Error executing analysis: {exc}")

    # Render Results if Available
    if st.session_state.analysis_result:
        res = st.session_state.analysis_result
        st.markdown("---")

        # 1. Overall Score Hero
        render_overall_score(
            ats_score=res.get("ATS_score", 0),
            interpretation=res.get("interpretation", ""),
        )

        for warn_msg in res.get("warnings", []):
            st.warning(warn_msg)

        # 2. PDF Export Button
        col_pdf, _ = st.columns([1, 3])
        with col_pdf:
            if "generated_pdf_bytes" not in st.session_state:
                st.session_state.generated_pdf_bytes = None

            if st.session_state.generated_pdf_bytes is None:
                if st.button("📥 Generate Detailed PDF Report", use_container_width=True):
                    with st.spinner("Compiling HTML report & rendering PDF..."):
                        try:
                            st.session_state.generated_pdf_bytes = client.generate_pdf(res, token=st.session_state.token)
                            st.rerun()
                        except Exception as e:
                            st.error(f"PDF generation error: {e}")
            else:
                st.download_button(
                    label="⬇️ Click to Download PDF",
                    data=st.session_state.generated_pdf_bytes,
                    file_name=f"ats_evaluation_report_{uploaded_file.name if uploaded_file else 'resume'}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

        # 3. Component Breakdown (5 Pillars)
        cs = res.get("component_scores", {})
        render_component_breakdown(cs)

        # 4. JD Alignment (if JD was provided)
        jd_match = res.get("jd_match_analysis") or res.get("jd_comparison")
        if jd_match:
            render_jd_comparison(jd_match)

        # 5. Skill Validation Matrix
        svd = res.get("skill_validation_details")
        if svd:
            render_skill_validation_matrix(svd)

        # 6. Strengths
        render_strengths(res.get("strengths", []))

        # 7. Prioritized Strategic Recommendations
        render_recommendations(
            recommendations=res.get("recommendations", []),
            recommendation_summary=res.get("recommendation_summary", ""),
            estimated_improvement=res.get("estimated_improvement", 0.0),
        )

        # 8. Actionable Issues & Diagnostic Fixes
        render_issue_details(res.get("detailed_feedback", []))

        # 9. Agentic AI Reflection & Optimization Coach
        render_agent_optimizer_section(
            client=client,
            analysis_result=res,
            job_description=jd_input,
        )

