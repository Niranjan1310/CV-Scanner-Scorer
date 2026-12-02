"""
Agentic AI Resume Optimizer & Human-in-the-Loop Clarification UI Component
"""

import html
from typing import Any, Dict
import streamlit as st


def _execute_optimization(
    client,
    resume_text: str,
    parsed_resume: Dict[str, Any],
    job_description: str,
    target_score: float,
    max_iterations: int,
) -> bool:
    """Invoke the backend multi-agent optimizer and store the result in session state."""
    try:
        opt_res = client.optimize_resume(
            resume_text=resume_text,
            parsed_resume=parsed_resume,
            job_description=job_description.strip(),
            user_clarifications=st.session_state.user_clarifications,
            target_score=float(target_score),
            max_iterations=int(max_iterations),
            token=st.session_state.token,
        )
        st.session_state.optimization_result = opt_res
        return True
    except Exception as exc:
        st.error(f"Error running agent optimizer: {exc}")
        return False


def render_agent_optimizer_section(
    client,
    analysis_result: Dict[str, Any],
    job_description: str,
):
    """Render controls, live reflection trace, HITL form, and Before/After optimization results."""
    st.markdown("---")
    st.markdown("## 🤖 Agentic AI Resume Optimizer & Fact-Check Coach")
    st.markdown(
        "Launch a stateful **Planner → Rewriter ↔ Fact-Check Critic → Re-Scorer** agent loop "
        "to iteratively strengthen weak sections without fabricating experience."
    )

    resume_text = analysis_result.get("resume_text") or ""
    parsed_resume = analysis_result.get("parsed_resume")

    if not resume_text or not parsed_resume:
        st.info("Re-run **Run Full ATS Analysis** to enable the Agentic Optimizer for this resume.")
        return

    if "optimization_result" not in st.session_state:
        st.session_state.optimization_result = None
    if "user_clarifications" not in st.session_state:
        st.session_state.user_clarifications = {}

    col_target, col_cycles, col_action = st.columns([1.2, 1.2, 1.6])
    with col_target:
        target_score = st.slider("Target ATS Score", min_value=70, max_value=95, value=85, step=5)
    with col_cycles:
        max_iterations = st.selectbox("Max Agent Cycles", options=[1, 2, 3], index=1)
    with col_action:
        st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        run_opt = st.button(
            "🤖 Launch Multi-Agent Optimizer",
            type="primary",
            use_container_width=True,
        )

    if run_opt:
        with st.spinner("Running Planner, Rewriter, Fact-Check Critic & Deterministic Re-Scorer..."):
            if _execute_optimization(
                client, resume_text, parsed_resume, job_description, target_score, max_iterations
            ):
                opt_msg = st.session_state.optimization_result.get("stop_reason", "")
                st.success(f"Agent optimization finished: {opt_msg}")

    opt = st.session_state.optimization_result
    if not opt:
        return

    # 1. Trajectory & Guardrail KPI Row
    init_score = float(opt.get("initial_score", 0.0))
    final_score = float(opt.get("final_score", 0.0))
    delta = float(opt.get("score_delta", 0.0))
    trajectory = " → ".join(f"{s:.1f}" for s in opt.get("score_trajectory", []))
    guardrail_ok = opt.get("hallucination_guardrail_passed", True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Before Score", f"{init_score:.1f}/100")
    k2.metric("After Agent Optimization", f"{final_score:.1f}/100", delta=f"{delta:+.1f} pts")
    k3.metric("Agent Cycles", f"{opt.get('iterations_completed', 0)}")
    k4.metric("Fact-Check Guardrail", "PASSED" if guardrail_ok else "FLAGGED")

    st.caption(f"Score Trajectory: `{trajectory}` • {opt.get('stop_reason', '')}")

    if opt.get("before_jd_match") is not None and opt.get("after_jd_match") is not None:
        jd_before = float(opt["before_jd_match"])
        jd_after = float(opt["after_jd_match"])
        st.caption(
            f"JD Keyword Alignment: `{jd_before:.1f}% → {jd_after:.1f}%` "
            f"({jd_after - jd_before:+.1f}%)"
        )

    # 2. Applied Improvements Summary
    applied_changes = opt.get("applied_changes", [])
    if applied_changes:
        st.markdown("#### Verified Edits Applied")
        for change in applied_changes:
            st.markdown(f"- {change}")

    # 3. Step-by-Step Multi-Agent Reasoning Trace
    with st.expander("🧠 Agent Reasoning & Tool Execution Trace", expanded=True):
        for step in opt.get("agent_trace", []):
            status = str(step.get("status", "completed")).upper()
            badge_color = "#10b981" if status in ("COMPLETED", "APPROVED") else (
                "#f43f5e" if status == "REJECTED" else "#f59e0b"
            )
            tools = html.escape(", ".join(step.get("tools_used", [])) or "none")
            agent_name = html.escape(str(step.get("agent", "")))
            action_txt = html.escape(str(step.get("action", "")))
            details_txt = html.escape(str(step.get("details", "")))
            score_txt = (
                f" | Score: {step['score_snapshot']:.1f}"
                if step.get("score_snapshot") is not None
                else ""
            )
            st.markdown(
                f"""
                <div class="ats-card" style="padding: 12px 16px; margin-bottom: 10px; border-left: 4px solid {badge_color};">
                    <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.86rem;">
                        <strong>Step {step.get('step')} • {agent_name}</strong>
                        <span style="color:{badge_color}; font-weight:700;">{html.escape(status)}{score_txt}</span>
                    </div>
                    <div style="color:#cbd5e1; font-size:0.88rem; margin-top:4px;">
                        {action_txt}: {details_txt}
                    </div>
                    <div style="color:#64748b; font-size:0.78rem; margin-top:4px;">
                        Tools called: <code>{tools}</code> (Cycle {step.get('iteration')})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 4. Before vs. After Content Diff & Export
    with st.expander("📝 Before vs. After Rewritten Sections", expanded=False):
        c_before, c_after = st.columns(2)
        with c_before:
            st.markdown("**Original Summary**")
            st.info(parsed_resume.get("professional_summary") or "_No summary extracted._")
        with c_after:
            st.markdown("**Agent-Optimized Summary**")
            st.success(opt.get("optimized_summary") or "_Unchanged._")

        opt_projs = opt.get("optimized_projects", [])
        if opt_projs:
            st.markdown("**Optimized Project Descriptions**")
            for proj in opt_projs:
                if isinstance(proj, dict) and proj.get("title"):
                    st.markdown(f"- **{proj.get('title')}:** {proj.get('description', '')}")

        st.markdown("**Optimized Resume Text Preview**")
        st.text_area(
            "Copy or download ATS-ready text:",
            value=opt.get("optimized_resume_text", ""),
            height=260,
            key="optimized_resume_preview",
        )
        st.download_button(
            "⬇️ Download Optimized Resume (.txt)",
            data=opt.get("optimized_resume_text", ""),
            file_name="optimized_resume.txt",
            mime="text/plain",
        )

    # 5. Human-in-the-Loop (HITL) Clarification Loop
    questions = opt.get("clarification_questions", [])
    if questions:
        st.markdown("#### 💬 Human-in-the-Loop Skill Verification")
        st.caption(
            "The Planner Agent identified potential JD gaps or unvalidated skills. "
            "Confirm only real experience below so the Rewriter & Critic can safely incorporate it."
        )
        with st.form("hitl_clarification_form"):
            pending_inputs: Dict[str, str] = {}
            for idx, q_text in enumerate(questions):
                topic = q_text.split(":", 1)[0].strip() if ":" in q_text else f"gap_{idx + 1}"
                existing_val = st.session_state.user_clarifications.get(topic, "")
                ans = st.text_input(
                    q_text,
                    value=existing_val,
                    placeholder="e.g., Used Docker Compose to containerize FastAPI services in my ATS project",
                    key=f"hitl_q_{idx}",
                )
                pending_inputs[topic] = ans

            re_run_hitl = st.form_submit_button("🔄 Re-Run Agents with Verified Details")

        if re_run_hitl:
            cleaned = {k: v.strip() for k, v in pending_inputs.items() if v and v.strip()}
            st.session_state.user_clarifications.update(cleaned)
            with st.spinner("Re-running agents with your verified clarifications..."):
                if _execute_optimization(
                    client, resume_text, parsed_resume, job_description, target_score, max_iterations
                ):
                    st.rerun()
