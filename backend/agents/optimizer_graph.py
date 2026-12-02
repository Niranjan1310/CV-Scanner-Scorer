"""LangGraph stateful multi-agent reflection graph for ATS resume optimization."""

import copy
import json
import logging
from typing import Any, Callable, Dict, List, Optional

import spacy
from langgraph.graph import END, START, StateGraph
from sentence_transformers import SentenceTransformer

from backend.agents.state import AgentState, AgentStepLog
from backend.agents.tools import (
    PLANNER_TOOL_SCHEMAS,
    apply_verified_rewrite,
    build_planner_tool_executor,
    evaluate_resume_snapshot,
    render_resume_text,
    verify_factual_grounding,
)
from backend.services.groq_parser import (
    _try_parse_json,
    call_groq_json,
    call_groq_with_tools,
    parse_job_description,
)

logger = logging.getLogger("ats_resume_scorer")


PLANNER_SYSTEM_PROMPT = (
    "You are the Diagnostic Planner Agent inside an ATS Resume Optimization system. "
    "Use the provided diagnostic tools to inspect the candidate's ATS component gaps, "
    "JD missing keywords, and skill evidence before planning edits. "
    "Then return ONLY a valid JSON object matching:\n"
    "{\n"
    '  "priority_pillars": ["formatting"|"keywords"|"content"|"skill_validation"|"ats_compatibility"],\n'
    '  "strategy": "2-3 sentence targeted optimization strategy",\n'
    '  "target_sections": ["professional_summary", "experience", "projects"],\n'
    '  "verified_skills_to_highlight": ["skills already in resume or user clarifications to weave into bullets"],\n'
    '  "clarification_questions": [\n'
    '    {"topic": "missing skill or gap name", "question": "concise question asking candidate if they have real experience with it"}\n'
    "  ]\n"
    "}\n"
    "Never recommend inventing fake experience. Ask clarification questions only for genuine gaps."
)

REWRITER_SYSTEM_PROMPT = (
    "You are the Resume Rewriter Agent. Improve weak resume sections using strong action verbs, "
    "ATS keywords, and clear project evidence while staying 100% faithful to the candidate's facts. "
    "STRICT TRUTH RULES:\n"
    "1. NEVER invent numbers, percentages, dollar figures, user counts, companies, or job titles.\n"
    "2. ONLY add new tools/skills if they appear in the original resume OR in Verified User Clarifications.\n"
    "3. Keep each bullet concise and ATS-friendly.\n"
    "Return ONLY valid JSON matching:\n"
    "{\n"
    '  "professional_summary": "rewritten 2-4 sentence summary",\n'
    '  "experience_updates": [\n'
    '    {"index": 0, "description": "bullet 1\\nbullet 2"}\n'
    "  ],\n"
    '  "project_updates": [\n'
    '    {"index": 0, "description": "rewritten description explicitly highlighting verified skills used"}\n'
    "  ],\n"
    '  "rationale": "brief explanation of improvements"\n'
    "}"
)

CRITIC_SYSTEM_PROMPT = (
    "You are the Fact-Check Critic Agent acting as an anti-hallucination guardrail. "
    "Compare the Draft Rewrite strictly against the Original Resume and Verified User Clarifications. "
    "Reject the draft if ANY new technical skill/tool, fake company, job title, or fabricated metric "
    "appears that is NOT supported by the Original Resume or Verified User Clarifications. "
    "Note: Rephrasing existing experience with stronger action verbs or ATS phrasing IS allowed.\n"
    "Return ONLY valid JSON matching:\n"
    "{\n"
    '  "approved": true,\n'
    '  "issues": ["list of specific hallucination/grounding issues if rejected, empty if approved"],\n'
    '  "feedback": "actionable correction instruction for Rewriter if rejected"\n'
    "}"
)


class ResumeOptimizerGraph:
    """LangGraph cyclic workflow: Baseline -> Planner -> Rewriter <-> Critic -> Re-Scorer."""

    def __init__(
        self,
        embedder: SentenceTransformer,
        nlp: spacy.Language,
        history_insights_loader: Optional[Callable[[str], List[str]]] = None,
    ):
        self.embedder = embedder
        self.nlp = nlp
        self.history_insights_loader = history_insights_loader
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("baseline", self.node_baseline)
        builder.add_node("planner", self.node_planner)
        builder.add_node("rewriter", self.node_rewriter)
        builder.add_node("critic", self.node_critic)
        builder.add_node("rescorer", self.node_rescorer)

        builder.add_edge(START, "baseline")
        builder.add_edge("baseline", "planner")
        builder.add_edge("planner", "rewriter")
        builder.add_edge("rewriter", "critic")
        builder.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {"rewriter": "rewriter", "rescorer": "rescorer"},
        )
        builder.add_conditional_edges(
            "rescorer",
            self._route_after_rescorer,
            {"planner": "planner", END: END},
        )
        return builder.compile()

    def _log_step(
        self,
        state: AgentState,
        agent: str,
        action: str,
        status: str,
        details: str,
        tools_used: Optional[List[str]] = None,
        score_snapshot: Optional[float] = None,
    ) -> None:
        trace = state.setdefault("agent_trace", [])
        entry: AgentStepLog = {
            "step": len(trace) + 1,
            "iteration": state.get("iteration", 0),
            "agent": agent,
            "action": action,
            "status": status,
            "tools_used": tools_used or [],
            "details": details,
            "score_snapshot": score_snapshot,
        }
        trace.append(entry)

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    def node_baseline(self, state: AgentState) -> AgentState:
        """Compute deterministic baseline score, JD gaps, and optional Supabase memory."""
        jd_text = (state.get("job_description") or "").strip()
        jd_keywords = list(state.get("jd_keywords") or [])
        if jd_text and not jd_keywords:
            parsed_jd = parse_job_description(jd_text)
            jd_keywords = list(
                set(
                    parsed_jd.get("keywords", [])
                    + parsed_jd.get("required_skills", [])
                    + parsed_jd.get("preferred_skills", [])
                )
            )
            state["jd_keywords"] = jd_keywords

        history_insights: List[str] = list(state.get("history_insights") or [])
        if not history_insights and self.history_insights_loader and state.get("user_id"):
            try:
                history_insights = self.history_insights_loader(state["user_id"])
            except Exception as exc:
                logger.warning(f"History insights lookup skipped: {exc}")
        state["history_insights"] = history_insights

        baseline = evaluate_resume_snapshot(
            resume_text=state["original_resume_text"],
            parsed_resume=state["original_parsed_resume"],
            embedder=self.embedder,
            nlp=self.nlp,
            job_description=jd_text,
            jd_keywords=jd_keywords,
        )
        state["initial_evaluation"] = baseline
        state["current_evaluation"] = baseline
        state["score_trajectory"] = [baseline["ats_score"]]

        tools_used = ["evaluate_resume_snapshot"]
        if jd_text:
            tools_used.append("compare_resume_with_jd")
        if history_insights:
            tools_used.append("supabase_history_memory")

        self._log_step(
            state,
            agent="BaselineEvaluator",
            action="Computed deterministic initial ATS score & gaps",
            status="completed",
            tools_used=tools_used,
            details=(
                f"Initial score {baseline['ats_score']}/100. "
                f"Lowest pillar: {baseline['pillar_gaps'][0]['pillar']} "
                f"({baseline['pillar_gaps'][0]['score']}/{baseline['pillar_gaps'][0]['max_score']})."
            ),
            score_snapshot=baseline["ats_score"],
        )
        return state

    def node_planner(self, state: AgentState) -> AgentState:
        """Diagnose component weaknesses via Groq tool calling and plan targeted rewrites."""
        state["iteration"] = state.get("iteration", 0) + 1
        state["rewrite_attempt"] = 0
        state["critic_feedback"] = ""

        tool_executor = build_planner_tool_executor(state)
        eval_data = state["current_evaluation"]
        parsed = state["working_parsed_resume"]

        user_prompt = (
            f"Optimization Iteration: {state['iteration']} of {state['max_iterations']}\n"
            f"Current ATS Score: {eval_data['ats_score']} | Target Score: {state['target_score']}\n"
            f"Candidate Clarifications Already Provided: {json.dumps(state.get('user_clarifications') or {})}\n"
            f"Job Description Snippet: {(state.get('job_description') or 'None provided')[:1500]}\n"
            f"Experience Entries Count: {len(parsed.get('experience', []))}, "
            f"Projects Count: {len(parsed.get('projects', []))}\n\n"
            "Call the diagnostic tools first, then produce your JSON optimization plan."
        )

        tools_called: List[str] = []
        plan: Optional[Dict[str, Any]] = None
        try:
            tool_resp = call_groq_with_tools(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                tools=PLANNER_TOOL_SCHEMAS,
                tool_executor=tool_executor,
                max_tool_rounds=4,
            )
            tools_called = [item["tool"] for item in tool_resp.get("tool_trace", [])]
            plan = _try_parse_json(tool_resp.get("content", ""))
        except Exception as exc:
            logger.warning(f"Planner tool-calling fallback triggered: {exc}")

        if not isinstance(plan, dict):
            # Fallback to direct JSON planner without tool calling
            try:
                fallback_prompt = (
                    user_prompt
                    + f"\nDiagnostic Snapshot:\n{json.dumps(eval_data, default=str)[:3000]}"
                )
                plan = call_groq_json(PLANNER_SYSTEM_PROMPT, fallback_prompt)
            except Exception as exc:
                logger.warning(f"Planner JSON fallback using heuristic plan: {exc}")
                plan = self._heuristic_plan(eval_data)

        state["plan"] = plan

        # Collect up to 3 HITL clarification questions for gaps not yet answered
        clarified_topics = {k.strip().lower() for k in (state.get("user_clarifications") or {})}
        questions: List[str] = list(state.get("clarification_questions") or [])
        for q_item in plan.get("clarification_questions", []):
            if isinstance(q_item, dict):
                topic = str(q_item.get("topic") or "").strip()
                q_text = str(q_item.get("question") or "").strip()
                if q_text and topic.lower() not in clarified_topics and q_text not in questions:
                    label = f"{topic}: {q_text}" if topic else q_text
                    questions.append(label)
            elif isinstance(q_item, str) and q_item.strip() and q_item.strip() not in questions:
                questions.append(q_item.strip())
        state["clarification_questions"] = questions[:3]

        self._log_step(
            state,
            agent="PlannerAgent",
            action="Diagnosed gaps and built optimization plan",
            status="completed",
            tools_used=tools_called or ["diagnostic_snapshot"],
            details=str(plan.get("strategy") or "Prioritized lowest-scoring ATS pillars."),
            score_snapshot=eval_data["ats_score"],
        )
        return state

    def _heuristic_plan(self, eval_data: Dict[str, Any]) -> Dict[str, Any]:
        top_pillars = [item["pillar"] for item in eval_data.get("pillar_gaps", [])[:2]]
        jd = eval_data.get("jd_comparison") or {}
        unvalidated = (eval_data.get("skill_validation_details") or {}).get("unvalidated", [])
        missing_kw = jd.get("missing_keywords", [])
        questions = [
            {
                "topic": kw,
                "question": f"Have you applied {kw} in any project or work role? Describe briefly.",
            }
            for kw in (missing_kw[:2] or unvalidated[:2])
        ]
        return {
            "priority_pillars": top_pillars,
            "strategy": "Strengthen bullet action verbs and connect listed skills explicitly to project descriptions.",
            "target_sections": ["professional_summary", "experience", "projects"],
            "verified_skills_to_highlight": unvalidated[:5],
            "clarification_questions": questions,
        }

    def node_rewriter(self, state: AgentState) -> AgentState:
        """Rewrite targeted summary, experience, and project descriptions grounded in candidate facts."""
        state["rewrite_attempt"] = state.get("rewrite_attempt", 0) + 1
        working = state["working_parsed_resume"]

        editable_payload = {
            "professional_summary": working.get("professional_summary", ""),
            "skills": working.get("skills", []),
            "experience": [
                {
                    "index": idx,
                    "job_title": exp.get("job_title", ""),
                    "company": exp.get("company", ""),
                    "description": exp.get("description", ""),
                }
                for idx, exp in enumerate(working.get("experience", []))
                if isinstance(exp, dict)
            ],
            "projects": [
                {
                    "index": idx,
                    "title": proj.get("title", ""),
                    "technologies": proj.get("technologies", []),
                    "description": proj.get("description", ""),
                }
                for idx, proj in enumerate(working.get("projects", []))
                if isinstance(proj, dict)
            ],
        }

        critic_note = ""
        if state.get("critic_feedback"):
            critic_note = (
                "\nCRITICAL CORRECTION FROM FACT-CHECK CRITIC (YOU MUST FIX THIS):\n"
                + state["critic_feedback"]
                + "\n"
            )

        user_prompt = (
            f"Planner Strategy:\n{json.dumps(state.get('plan') or {}, indent=2)}\n\n"
            f"Target JD Missing Keywords (use ONLY if candidate actually has them):\n"
            f"{json.dumps(((state['current_evaluation'].get('jd_comparison') or {}).get('missing_keywords', []))[:15])}\n\n"
            f"Verified User Clarifications (ground truth facts provided by candidate):\n"
            f"{json.dumps(state.get('user_clarifications') or {}, indent=2)}\n"
            f"{critic_note}\n"
            f"Current Editable Resume Sections:\n{json.dumps(editable_payload, indent=2)}\n\n"
            "Rewrite ONLY the sections that need stronger ATS alignment and action verbs. "
            "Keep every fact and metric strictly grounded."
        )

        draft = call_groq_json(REWRITER_SYSTEM_PROMPT, user_prompt)
        state["draft_rewrite"] = draft

        self._log_step(
            state,
            agent="RewriterAgent",
            action=f"Generated targeted section rewrites (attempt {state['rewrite_attempt']})",
            status="completed",
            tools_used=[],
            details=str(draft.get("rationale") or "Rewrote summary and bullet points for ATS clarity."),
            score_snapshot=state["current_evaluation"]["ats_score"],
        )
        return state

    def node_critic(self, state: AgentState) -> AgentState:
        """Verify draft rewrites deterministically and semantically for zero hallucinations."""
        draft = state.get("draft_rewrite") or {}
        clarifications = state.get("user_clarifications") or {}

        det_flags = verify_factual_grounding(
            original_resume_text=state["original_resume_text"],
            original_parsed_resume=state["original_parsed_resume"],
            draft_rewrite=draft,
            user_clarifications=clarifications,
        )

        llm_issues: List[str] = []
        llm_feedback = ""
        llm_approved = True

        # Ask LLM Fact-Check Critic to inspect semantic truthfulness as well
        critic_prompt = (
            f"Original Parsed Resume:\n{json.dumps(state['original_parsed_resume'], default=str)[:4500]}\n\n"
            f"Verified User Clarifications:\n{json.dumps(clarifications, default=str)}\n\n"
            f"Draft Rewrite to Audit:\n{json.dumps(draft, default=str)[:3500]}\n\n"
            "Flag any newly invented tools, roles, companies, or unsupported claims."
        )
        try:
            critic_verdict = call_groq_json(CRITIC_SYSTEM_PROMPT, critic_prompt)
            llm_approved = bool(critic_verdict.get("approved", True))
            llm_issues = [str(x) for x in critic_verdict.get("issues", []) if str(x).strip()]
            llm_feedback = str(critic_verdict.get("feedback") or "").strip()
        except Exception as exc:
            logger.warning(f"LLM Critic fallback to deterministic verification: {exc}")

        all_flags = det_flags + llm_issues
        approved = (len(det_flags) == 0) and llm_approved

        state["hallucination_flags"] = all_flags
        state["critic_approved"] = approved
        state["critic_feedback"] = (
            "; ".join(all_flags) + (f" | {llm_feedback}" if llm_feedback else "")
            if not approved
            else ""
        )

        self._log_step(
            state,
            agent="FactCheckCriticAgent",
            action="Audited draft rewrites against original resume facts",
            status="approved" if approved else "rejected",
            tools_used=["verify_factual_grounding", "llm_fact_audit"],
            details=(
                "Passed all grounding checks with zero unverified claims."
                if approved
                else f"Rejected draft: {state['critic_feedback']}"
            ),
            score_snapshot=state["current_evaluation"]["ats_score"],
        )
        return state

    def node_rescorer(self, state: AgentState) -> AgentState:
        """Apply approved rewrite, recompute deterministic score, and update trajectory."""
        prev_eval = state["current_evaluation"]

        if state.get("critic_approved"):
            updated_parsed, changes = apply_verified_rewrite(
                state["working_parsed_resume"],
                state.get("draft_rewrite") or {},
                user_clarifications=state.get("user_clarifications"),
            )
            state["working_parsed_resume"] = updated_parsed
            state["working_resume_text"] = render_resume_text(updated_parsed)
            state.setdefault("applied_changes", []).extend(changes)
        else:
            # Skip unverified draft to protect truthfulness
            self._log_step(
                state,
                agent="ReScorerNode",
                action="Skipped unverified rewrite draft",
                status="skipped",
                tools_used=[],
                details="Rewrite stayed unapproved after retry limit; preserved previous verified state.",
                score_snapshot=prev_eval["ats_score"],
            )
            state["score_trajectory"].append(prev_eval["ats_score"])
            state["stop_reason"] = "Stopped after Fact-Check Critic rejected ungrounded edits."
            return state

        prev_score = prev_eval["ats_score"]
        new_eval = evaluate_resume_snapshot(
            resume_text=state["working_resume_text"],
            parsed_resume=state["working_parsed_resume"],
            embedder=self.embedder,
            nlp=self.nlp,
            job_description=state.get("job_description") or "",
            jd_keywords=state.get("jd_keywords"),
        )
        state["current_evaluation"] = new_eval
        new_score = new_eval["ats_score"]
        state["score_trajectory"].append(new_score)

        delta = round(new_score - prev_score, 1)
        self._log_step(
            state,
            agent="ReScorerNode",
            action="Re-evaluated optimized resume with deterministic ATS engine",
            status="completed",
            tools_used=["evaluate_resume_snapshot", "validate_skills_with_projects"],
            details=(
                f"Score moved from {prev_score} -> {new_score} "
                f"({'+' if delta >= 0 else ''}{delta} pts)."
            ),
            score_snapshot=new_score,
        )

        if new_score >= state["target_score"]:
            state["stop_reason"] = f"Target ATS score ({state['target_score']}) reached."
        elif new_score <= prev_score and state["iteration"] >= 1:
            state["stop_reason"] = "Score plateaued; no further iteration needed."
        elif state["iteration"] >= state["max_iterations"]:
            state["stop_reason"] = f"Completed maximum {state['max_iterations']} optimization cycle(s)."
        else:
            state["stop_reason"] = ""

        return state

    # ------------------------------------------------------------------
    # LangGraph Conditional Routing & Execution
    # ------------------------------------------------------------------

    def _route_after_critic(self, state: AgentState) -> str:
        if not state.get("critic_approved") and state.get("rewrite_attempt", 0) < state.get("max_rewrite_attempts", 2):
            return "rewriter"
        return "rescorer"

    def _route_after_rescorer(self, state: AgentState) -> str:
        return END if state.get("stop_reason") else "planner"

    def run(self, initial_state: AgentState) -> Dict[str, Any]:
        """Execute the compiled LangGraph state machine until target, plateau, or cycle cap."""
        state: AgentState = copy.deepcopy(initial_state)
        state.setdefault("working_parsed_resume", copy.deepcopy(state["original_parsed_resume"]))
        state.setdefault("working_resume_text", state["original_resume_text"])
        state.setdefault("max_iterations", 2)
        state.setdefault("max_rewrite_attempts", 2)
        state.setdefault("target_score", 85.0)
        state.setdefault("iteration", 0)
        state.setdefault("applied_changes", [])
        state.setdefault("agent_trace", [])
        state.setdefault("clarification_questions", [])
        state.setdefault("stop_reason", "")

        state = self.graph.invoke(state, config={"recursion_limit": 50})

        init_eval = state["initial_evaluation"]
        final_eval = state["current_evaluation"]
        init_jd = init_eval.get("jd_comparison") or {}
        final_jd = final_eval.get("jd_comparison") or {}

        # Deduplicate applied change summaries cleanly
        seen_changes = set()
        unique_changes = [
            c for c in state.get("applied_changes", [])
            if not (c in seen_changes or seen_changes.add(c))
        ]

        return {
            "initial_score": init_eval["ats_score"],
            "final_score": final_eval["ats_score"],
            "score_delta": round(final_eval["ats_score"] - init_eval["ats_score"], 1),
            "score_trajectory": state["score_trajectory"],
            "before_components": init_eval["component_scores"],
            "after_components": final_eval["component_scores"],
            "before_jd_match": init_jd.get("match_percentage"),
            "after_jd_match": final_jd.get("match_percentage"),
            "optimized_summary": state["working_parsed_resume"].get("professional_summary", ""),
            "optimized_experience": state["working_parsed_resume"].get("experience", []),
            "optimized_projects": state["working_parsed_resume"].get("projects", []),
            "optimized_skills": state["working_parsed_resume"].get("skills", []),
            "optimized_resume_text": state["working_resume_text"],
            "applied_changes": unique_changes,
            "clarification_questions": state.get("clarification_questions", []),
            "hallucination_guardrail_passed": bool(state.get("critic_approved", True)),
            "iterations_completed": state["iteration"],
            "stop_reason": state.get("stop_reason", ""),
            "agent_trace": state["agent_trace"],
        }


def run_resume_optimization(
    resume_text: str,
    parsed_resume: Dict[str, Any],
    embedder: SentenceTransformer,
    nlp: spacy.Language,
    job_description: str = "",
    jd_keywords: Optional[List[str]] = None,
    user_clarifications: Optional[Dict[str, str]] = None,
    target_score: float = 85.0,
    max_iterations: int = 2,
    user_id: str = "",
    history_insights_loader: Optional[Callable[[str], List[str]]] = None,
) -> Dict[str, Any]:
    """Convenience entrypoint to execute the multi-agent resume optimizer."""
    graph = ResumeOptimizerGraph(
        embedder=embedder,
        nlp=nlp,
        history_insights_loader=history_insights_loader,
    )
    initial_state: AgentState = {
        "user_id": user_id,
        "original_resume_text": resume_text,
        "original_parsed_resume": copy.deepcopy(parsed_resume),
        "working_parsed_resume": copy.deepcopy(parsed_resume),
        "working_resume_text": resume_text,
        "job_description": job_description,
        "jd_keywords": jd_keywords or [],
        "user_clarifications": user_clarifications or {},
        "target_score": target_score,
        "max_iterations": max_iterations,
    }
    return graph.run(initial_state)
