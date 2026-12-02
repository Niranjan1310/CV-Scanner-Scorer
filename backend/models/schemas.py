from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class ComponentScores(BaseModel):
    formatting: float
    keywords: float
    content: float
    skill_validation: float
    ats_compatibility: float

class JDComparison(BaseModel):
    match_percentage: float
    semantic_similarity: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    skills_gap: List[str]

class SkillValidationDetails(BaseModel):
    validated: List[Dict[str, Any]] = []       # [{'skill': str, 'projects': [str]}]
    unvalidated: List[str] = []                # ['Flask', 'A/B Testing', ...]
    total: int = 0
    validated_count: int = 0
    validation_pct: float = 0.0

class IssueDetail(BaseModel):
    issue_title: str
    severity_level: str
    ats_impact: str
    explanation: str
    where_it_appears: str
    how_to_fix: str
    action_items: List[str] = []
    example_improvement: str

class RecommendationItem(BaseModel):
    title: str
    description: str
    priority_icon: str
    priority_label: str
    priority_value: str
    impact_score: float
    category: str
    action_items: List[str] = []

class AnalysisResponse(BaseModel):
    ATS_score: float
    component_scores: ComponentScores
    issues_summary: List[str]
    detailed_feedback: List[IssueDetail]
    recommendations: List[RecommendationItem] = []
    recommendation_summary: str = ""
    estimated_improvement: float = 0.0
    grammar_results: Optional[Dict[str, Any]] = None
    location_results: Optional[Dict[str, Any]] = None
    jd_match_analysis: Optional[JDComparison] = None
    skill_validation_details: Optional[SkillValidationDetails] = None

    ats_score: float
    keyword_match: float = 0.0
    missing_keywords: List[str] = []
    matched_keywords: List[str] = []
    suggestions: List[str] = []
    strengths: List[str] = []
    critical_issues: List[str] = []
    skills: List[str] = []
    jd_comparison: Optional[JDComparison] = None
    warnings: List[str] = []
    interpretation: str = ""
    parsed_resume: Optional[Dict[str, Any]] = None
    resume_text: Optional[str] = None


class AgentStepSchema(BaseModel):
    step: int
    iteration: int
    agent: str
    action: str
    status: str
    tools_used: List[str] = []
    details: str
    score_snapshot: Optional[float] = None


class OptimizeRequest(BaseModel):
    resume_text: str
    parsed_resume: Dict[str, Any]
    job_description: str = ""
    user_clarifications: Dict[str, str] = {}
    target_score: float = Field(default=85.0, ge=50.0, le=100.0)
    max_iterations: int = Field(default=2, ge=1, le=3)


class OptimizeResponse(BaseModel):
    initial_score: float
    final_score: float
    score_delta: float
    score_trajectory: List[float]
    before_components: ComponentScores
    after_components: ComponentScores
    before_jd_match: Optional[float] = None
    after_jd_match: Optional[float] = None
    optimized_summary: str = ""
    optimized_experience: List[Dict[str, Any]] = []
    optimized_projects: List[Dict[str, Any]] = []
    optimized_skills: List[str] = []
    optimized_resume_text: str = ""
    applied_changes: List[str] = []
    clarification_questions: List[str] = []
    hallucination_guardrail_passed: bool = True
    iterations_completed: int = 0
    stop_reason: str = ""
    agent_trace: List[AgentStepSchema] = []