"""
Score Gauge and Component Breakdown Visualizers
"""

import streamlit as st
from typing import Dict, Any


def render_overall_score(ats_score: float, interpretation: str = ""):
    """Render the hero score display with color-coded grading."""
    score = round(float(ats_score), 1)

    if score >= 80:
        color = "#10b981"
        grade = "EXCELLENT"
        badge_bg = "rgba(16, 185, 129, 0.15)"
    elif score >= 65:
        color = "#f59e0b"
        grade = "GOOD FIT"
        badge_bg = "rgba(245, 158, 11, 0.15)"
    else:
        color = "#f43f5e"
        grade = "NEEDS REVISION"
        badge_bg = "rgba(244, 63, 94, 0.15)"

    st.markdown(
        f"""
        <div class="ats-card score-hero-box">
            <div style="display: inline-block; padding: 4px 12px; border-radius: 9999px; background: {badge_bg}; color: {color}; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.08em; margin-bottom: 8px;">
                {grade}
            </div>
            <div class="score-number" style="color: {color};">
                {score}<span style="font-size: 2rem; opacity: 0.6;">/100</span>
            </div>
            <div class="score-label">Overall ATS Compatibility Score</div>
            <p style="color: #cbd5e1; font-size: 1rem; margin-top: 12px; max-width: 600px; margin-left: auto; margin-right: auto;">
                {interpretation}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_component_breakdown(component_scores: Dict[str, float]):
    """Render the 5 pillar scores with visual progress bars."""
    st.markdown("### 📊 Scoring Pillars Breakdown")

    pillars = [
        ("Keywords & Terminology", component_scores.get("keywords", 0), 25.0, "#6366f1", "Match of required domain skills and terms"),
        ("Content & Achievements", component_scores.get("content", 0), 25.0, "#8b5cf6", "Action verbs and quantifiable metrics (% / $)"),
        ("Resume Formatting", component_scores.get("formatting", 0), 20.0, "#3b82f6", "Structure, headers, and bullet organization"),
        ("Skill Project Evidence", component_scores.get("skill_validation", 0), 15.0, "#10b981", "Cross-verified skills backed by projects"),
        ("ATS Parsing Compatibility", component_scores.get("ats_compatibility", 0), 15.0, "#06b6d4", "Clean typography, no tables/privacy risks"),
    ]

    cols = st.columns(len(pillars))
    for col, (name, val, max_val, color, desc) in zip(cols, pillars):
        pct = min(100, max(0, int(val / max_val * 100)))
        with col:
            st.markdown(
                f"""
                <div class="ats-card" style="padding: 16px; min-height: 160px;">
                    <div style="font-size: 0.82rem; font-weight: 600; color: #94a3b8; height: 36px;">{name}</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #f8fafc; margin: 4px 0;">
                        {val:.1f} <span style="font-size: 0.9rem; color: #64748b;">/{max_val:.0f}</span>
                    </div>
                    <div class="progress-container">
                        <div class="progress-fill" style="width: {pct}%; background: {color};"></div>
                    </div>
                    <div style="font-size: 0.75rem; color: #64748b; margin-top: 6px;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
