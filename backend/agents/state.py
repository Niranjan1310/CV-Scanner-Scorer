"""State definitions for the stateful multi-agent resume optimization graph."""

from typing import Any, Dict, List, Optional, TypedDict


class AgentStepLog(TypedDict, total=False):
    step: int
    iteration: int
    agent: str
    action: str
    status: str
    tools_used: List[str]
    details: str
    score_snapshot: Optional[float]


class AgentState(TypedDict, total=False):
    user_id: str
    original_resume_text: str
    original_parsed_resume: Dict[str, Any]
    working_resume_text: str
    working_parsed_resume: Dict[str, Any]

    job_description: str
    jd_keywords: List[str]
    user_clarifications: Dict[str, str]

    target_score: float
    max_iterations: int
    iteration: int
    rewrite_attempt: int
    max_rewrite_attempts: int

    history_insights: List[str]
    initial_evaluation: Dict[str, Any]
    current_evaluation: Dict[str, Any]
    score_trajectory: List[float]

    plan: Dict[str, Any]
    draft_rewrite: Dict[str, Any]
    critic_approved: bool
    critic_feedback: str
    hallucination_flags: List[str]
    clarification_questions: List[str]
    applied_changes: List[str]

    stop_reason: str
    agent_trace: List[AgentStepLog]
