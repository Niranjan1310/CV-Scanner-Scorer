"""
Issue Details, Strengths, and Skills Matrix UI Components
"""

import streamlit as st
from typing import List, Dict, Any


def render_strengths(strengths: List[str]):
    """Render green badges for resume highlights."""
    if not strengths:
        return
    st.markdown("### ✅ Resume Strengths")
    html_bullets = "".join(
        f'<div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px; color: #e2e8f0; font-size: 0.92rem;"><span style="color: #10b981; font-weight: bold;">✔</span> {s}</div>'
        for s in strengths
    )
    st.markdown(
        f"""
        <div class="ats-card" style="border-left: 4px solid #10b981; padding: 18px 24px;">
            {html_bullets}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_issue_details(issues: List[Dict[str, Any]]):
    """Render actionable diagnostic cards with before/after fixes."""
    st.markdown("### ⚠️ Actionable Recommendations & Fixes")

    if not issues:
        st.success("🎉 No major issues found! Your resume passes core ATS filters.")
        return

    for idx, issue in enumerate(issues):
        severity = issue.get("severity_level", "Moderate")
        css_class = "issue-card"
        badge_color = "#f43f5e"
        severity_icon = "🔴"
        if severity.lower() in ("moderate", "medium"):
            css_class = "issue-card issue-card-moderate"
            badge_color = "#f59e0b"
            severity_icon = "🟠"
        elif severity.lower() in ("low", "info"):
            css_class = "issue-card issue-card-low"
            badge_color = "#6366f1"
            severity_icon = "🔵"

        with st.expander(f"{severity_icon} {issue.get('issue_title', 'Issue')} ({severity} Priority)", expanded=(idx < 2)):
            st.markdown(
                f"""
                <div style="margin-bottom: 12px;">
                    <span style="background: rgba(255,255,255,0.08); padding: 4px 10px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; color: {badge_color};">
                        ATS IMPACT: {issue.get('ats_impact', 'Medium')}
                    </span>
                    <span style="margin-left: 10px; color: #94a3b8; font-size: 0.85rem;">
                        📍 {issue.get('where_it_appears', 'Throughout Resume')}
                    </span>
                </div>
                <p style="color: #cbd5e1; font-size: 0.95rem; margin-bottom: 12px;">
                    {issue.get('explanation', '')}
                </p>
                <div style="font-weight: 600; color: #f8fafc; font-size: 0.9rem; margin-bottom: 6px;">💡 How to Fix:</div>
                <p style="color: #94a3b8; font-size: 0.9rem;">
                    {issue.get('how_to_fix', '')}
                </p>
                """,
                unsafe_allow_html=True,
            )

            action_items = issue.get("action_items", [])
            if action_items:
                st.markdown("**Action Checklist:**")
                for item in action_items:
                    st.markdown(f"- {item}")

            example = issue.get("example_improvement", "")
            if example:
                st.markdown("**Example Improvement / Rewrite:**")
                st.markdown(f'<div class="code-box">{example}</div>', unsafe_allow_html=True)


def render_skill_validation_matrix(svd: Dict[str, Any]):
    """Render the project-validated vs unvalidated skills."""
    st.markdown("### 🧩 Skill Verification Matrix")

    validated = svd.get("validated", [])
    unvalidated = svd.get("unvalidated", [])
    val_pct = svd.get("validation_pct", 0.0)

    st.markdown(
        f"""
        <div style="margin-bottom: 12px; color: #94a3b8; font-size: 0.9rem;">
            Evidence Coverage: <strong style="color: #10b981;">{val_pct}%</strong> of listed skills are proven in projects or experience.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**Backed by Evidence ({len(validated)})**")
        if validated:
            tags = "".join(
                f'<span class="skill-tag tag-matched" title="Validated in: {", ".join(item.get("projects", []))}">'
                f'✔ {item.get("skill")} '
                f'<small style="opacity: 0.7;">({len(item.get("projects", []))} proj)</small>'
                f'</span>'
                for item in validated
            )
            st.markdown(f'<div class="ats-card">{tags}</div>', unsafe_allow_html=True)
        else:
            st.info("No skills could be validated by project mentions.")

    with col2:
        st.markdown(f"**Lacking Project Proof ({len(unvalidated)})**")
        if unvalidated:
            tags = "".join(
                f'<span class="skill-tag tag-missing">❌ {skill}</span>'
                for skill in unvalidated
            )
            st.markdown(f'<div class="ats-card">{tags}</div>', unsafe_allow_html=True)
        else:
            st.success("All listed skills are backed by projects!")


def render_jd_comparison(jd_data: Dict[str, Any]):
    """Render match percentage, semantic similarity, and missing keywords."""
    if not jd_data:
        return

    st.markdown("### 🎯 Job Description Alignment")

    match_pct = jd_data.get("match_percentage", 0.0)
    sem_sim = jd_data.get("semantic_similarity", 0.0)
    matched_kw = jd_data.get("matched_keywords", [])
    missing_kw = jd_data.get("missing_keywords", [])
    skills_gap = jd_data.get("skills_gap", [])

    c1, c2, c3 = st.columns(3)
    c1.metric("Keyword Overlap Match", f"{match_pct:.1f}%")
    c2.metric("Semantic Similarity", f"{sem_sim:.2f}")
    c3.metric("Missing JD Keywords", f"{len(missing_kw)}")

    if missing_kw:
        st.markdown("**Critical Missing Keywords (Add these to your resume!):**")
        tags = "".join(f'<span class="skill-tag tag-missing">+ {kw}</span>' for kw in missing_kw[:20])
        st.markdown(f'<div class="ats-card">{tags}</div>', unsafe_allow_html=True)

    if skills_gap:
        st.markdown("**Identified Skills Gap in JD:**")
        tags = "".join(f'<span class="skill-tag tag-neutral">{gap}</span>' for gap in skills_gap[:15])
        st.markdown(f'<div class="ats-card">{tags}</div>', unsafe_allow_html=True)


def render_recommendations(
    recommendations: List[Dict[str, Any]],
    recommendation_summary: str = "",
    estimated_improvement: float = 0.0,
):
    """Render prioritized strategic recommendations and estimated score uplift."""
    st.markdown("### 🚀 Prioritized Action Plan")

    if not recommendations:
        st.success("🎉 Excellent! No high-impact recommendations needed right now.")
        return

    if recommendation_summary:
        st.info(recommendation_summary)
    elif estimated_improvement > 0:
        st.caption(f"Estimated potential uplift: up to **+{estimated_improvement:.0f} pts**")

    for rec in recommendations:
        icon = rec.get("priority_icon", "🟠")
        label = rec.get("priority_label", "Priority")
        title = rec.get("title", "Recommendation")
        impact = float(rec.get("impact_score", 0.0) or 0.0)
        category = rec.get("category", "general").replace("_", " ").title()

        with st.expander(f"{icon} {title} — {label} (+{impact:.0f} pts impact)", expanded=(rec.get("priority_value") == "critical")):
            st.caption(f"Category: **{category}**")
            st.write(rec.get("description", ""))
            for step in rec.get("action_items", []):
                st.markdown(f"- {step}")
