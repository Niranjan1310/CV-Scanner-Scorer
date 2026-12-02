"""Deterministic verification, diagnostic, and memory tools exposed to the optimization agents."""

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import spacy
from sentence_transformers import SentenceTransformer

from backend.core.config import SCORE_WEIGHTS
from backend.services.ats_scorer import (
    calculate_overall_score,
    validate_skills_with_projects,
)
from backend.services.jd_matcher import compare_resume_with_jd
from backend.utils.file_utils import (
    get_default_grammar_results,
    get_default_location_results,
)
from backend.utils.matching import normalize_skill

STRONG_ACTION_VERBS = {
    "accelerated", "architected", "automated", "built", "championed",
    "collaborated", "constructed", "created", "delivered", "deployed",
    "designed", "developed", "diagnosed", "drove", "engineered",
    "enhanced", "established", "evaluated", "executed", "expanded",
    "fine-tuned", "formulated", "generated", "implemented", "improved",
    "increased", "integrated", "launched", "led", "maintained",
    "migrated", "modeled", "modernized", "optimized", "orchestrated",
    "pioneered", "produced", "reduced", "refactored", "researched",
    "resolved", "scaled", "shipped", "simplified", "spearheaded",
    "standardized", "streamlined", "structured", "tested", "trained",
    "transformed", "validated",
}

QUANTIFIED_CLAIM_PATTERN = re.compile(
    r"(?:\$\s*\d+(?:,\d{3})*(?:\.\d+)?[kKmMbB]?"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?\s*%"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?\s*percent\b"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?\s*[kKmMbB]?\+?\s+(?:users|customers|clients|engineers|members|projects|hours|days|months|years|requests|endpoints|pipelines|models|tables|datasets|ms|seconds|minutes)\b"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?[kKmMbBx]\+?(?!\w))",
    re.IGNORECASE,
)


def extract_action_verbs_from_resume(parsed_resume: Dict[str, Any]) -> List[str]:
    """Combine parser action verbs with strong action verbs found in updated bullets."""
    existing = list(parsed_resume.get("action_verbs", []))
    seen = {v.strip().lower() for v in existing if isinstance(v, str) and v.strip()}

    text_chunks: List[str] = []
    if parsed_resume.get("professional_summary"):
        text_chunks.append(str(parsed_resume["professional_summary"]))
    for exp in parsed_resume.get("experience", []):
        if isinstance(exp, dict) and exp.get("description"):
            text_chunks.append(str(exp["description"]))
    for proj in parsed_resume.get("projects", []):
        if isinstance(proj, dict) and proj.get("description"):
            text_chunks.append(str(proj["description"]))

    combined = " ".join(text_chunks).lower()
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", combined)
    for tok in tokens:
        if tok in STRONG_ACTION_VERBS and tok not in seen:
            seen.add(tok)
            existing.append(tok)

    return existing


def extract_keywords_from_resume(
    parsed_resume: Dict[str, Any],
    resume_text: str,
    jd_keywords: Optional[List[str]] = None,
) -> List[str]:
    """Preserve existing keywords and include any JD/canonical terms now present in text."""
    keywords = list(parsed_resume.get("keywords", []))
    seen = {normalize_skill(k) for k in keywords if isinstance(k, str) and k.strip()}

    lower_text = resume_text.lower()
    for term in (jd_keywords or []) + list(parsed_resume.get("skills", [])):
        if not isinstance(term, str) or not term.strip():
            continue
        norm = normalize_skill(term)
        if norm in seen:
            continue
        if term.lower() in lower_text or norm in lower_text:
            seen.add(norm)
            keywords.append(term.strip())

    return keywords


def render_resume_text(parsed_resume: Dict[str, Any]) -> str:
    """Render a clean ATS-readable resume representation from structured fields."""
    lines: List[str] = []
    name = (parsed_resume.get("name") or "").strip()
    if name:
        lines.append(name)

    contacts = [
        str(parsed_resume.get(field)).strip()
        for field in ("email", "phone", "linkedin", "github")
        if parsed_resume.get(field)
    ]
    if contacts:
        lines.append(" | ".join(contacts))

    summary = (parsed_resume.get("professional_summary") or "").strip()
    if summary:
        lines.extend(["", "PROFESSIONAL SUMMARY", summary])

    skills = [str(s).strip() for s in parsed_resume.get("skills", []) if str(s).strip()]
    if skills:
        lines.extend(["", "SKILLS", ", ".join(skills)])

    exp_entries = [e for e in parsed_resume.get("experience", []) if isinstance(e, dict)]
    if exp_entries:
        lines.extend(["", "EXPERIENCE"])
        for exp in exp_entries:
            header = f"{exp.get('job_title', '')} — {exp.get('company', '')}".strip(" —")
            dates = f"{exp.get('start_date', '')} - {exp.get('end_date', '')}".strip(" -")
            if header or dates:
                lines.append(f"{header} ({dates})" if dates else header)
            for raw_line in str(exp.get("description", "")).splitlines():
                cleaned = raw_line.strip()
                if not cleaned:
                    continue
                if not re.match(r"^[•\-\*◦\d]", cleaned):
                    cleaned = f"• {cleaned}"
                lines.append(cleaned)

    proj_entries = [p for p in parsed_resume.get("projects", []) if isinstance(p, dict)]
    if proj_entries:
        lines.extend(["", "PROJECTS"])
        for proj in proj_entries:
            title = str(proj.get("title", "")).strip()
            techs = [str(t).strip() for t in proj.get("technologies", []) if str(t).strip()]
            heading = f"{title} ({', '.join(techs)})" if title and techs else (title or ", ".join(techs))
            if heading:
                lines.append(heading)
            for raw_line in str(proj.get("description", "")).splitlines():
                cleaned = raw_line.strip()
                if not cleaned:
                    continue
                if not re.match(r"^[•\-\*◦\d]", cleaned):
                    cleaned = f"• {cleaned}"
                lines.append(cleaned)

    edu_entries = [e for e in parsed_resume.get("education", []) if isinstance(e, dict)]
    if edu_entries:
        lines.extend(["", "EDUCATION"])
        for edu in edu_entries:
            parts = [str(edu.get(k, "")).strip() for k in ("degree", "institution", "year") if edu.get(k)]
            if parts:
                lines.append(" — ".join(parts))

    certs = [str(c).strip() for c in parsed_resume.get("certifications", []) if str(c).strip()]
    if certs:
        lines.extend(["", "CERTIFICATIONS"])
        for cert in certs:
            lines.append(f"• {cert}")

    return "\n".join(lines).strip()


def evaluate_resume_snapshot(
    resume_text: str,
    parsed_resume: Dict[str, Any],
    embedder: SentenceTransformer,
    nlp: spacy.Language,
    job_description: str = "",
    jd_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run the deterministic ATS scorer + JD matcher on a candidate resume state."""
    skills = [str(s).strip() for s in parsed_resume.get("skills", []) if str(s).strip()]
    projects = [p for p in parsed_resume.get("projects", []) if isinstance(p, dict)]
    experience = [e for e in parsed_resume.get("experience", []) if isinstance(e, dict)]

    action_verbs = extract_action_verbs_from_resume(parsed_resume)
    keywords = extract_keywords_from_resume(parsed_resume, resume_text, jd_keywords)
    experience_months = sum(int(e.get("duration_months", 0) or 0) for e in experience)

    skill_validation = validate_skills_with_projects(
        skills=skills,
        projects=projects,
        experience_entries=experience,
        embedder=embedder,
    )

    scores = calculate_overall_score(
        text=resume_text,
        parsed_resume=parsed_resume,
        skills=skills,
        keywords=keywords,
        action_verbs=action_verbs,
        skill_validation_results=skill_validation,
        grammar_results=get_default_grammar_results(),
        location_results=get_default_location_results(),
        jd_keywords=jd_keywords,
        experience_months=experience_months,
    )

    component_scores = {
        "formatting": scores["formatting_score"],
        "keywords": scores["keywords_score"],
        "content": scores["content_score"],
        "skill_validation": scores["skill_validation_score"],
        "ats_compatibility": scores["ats_compatibility_score"],
    }

    pillar_gaps = []
    for name, max_pts in SCORE_WEIGHTS.items():
        earned = float(component_scores.get(name, 0.0))
        pillar_gaps.append({
            "pillar": name,
            "score": round(earned, 1),
            "max_score": float(max_pts),
            "deficit": round(max(0.0, float(max_pts) - earned), 1),
            "pct": round((earned / float(max_pts)) * 100.0, 1) if max_pts else 0.0,
        })
    pillar_gaps.sort(key=lambda item: item["deficit"], reverse=True)

    jd_comparison = None
    if job_description and job_description.strip() and jd_keywords:
        jd_comparison = compare_resume_with_jd(
            resume_text=resume_text,
            resume_keywords=keywords,
            resume_skills=skills,
            jd_text=job_description.strip(),
            jd_keywords=jd_keywords,
            embedder=embedder,
            nlp=nlp,
        )

    validated_raw = skill_validation.get("validated_skills", [])
    unvalidated_raw = skill_validation.get("unvalidated_skills", [])
    total_skills = len(validated_raw) + len(unvalidated_raw)

    return {
        "ats_score": float(scores["overall_score"]),
        "interpretation": scores.get("overall_interpretation", ""),
        "component_scores": component_scores,
        "pillar_gaps": pillar_gaps,
        "skill_validation_details": {
            "validated": [
                {"skill": item["skill"], "projects": item.get("projects", [])}
                for item in validated_raw
            ],
            "unvalidated": unvalidated_raw,
            "total": total_skills,
            "validated_count": len(validated_raw),
            "validation_pct": round((len(validated_raw) / total_skills * 100.0) if total_skills else 0.0, 1),
        },
        "jd_comparison": jd_comparison,
    }


def verify_factual_grounding(
    original_resume_text: str,
    original_parsed_resume: Dict[str, Any],
    draft_rewrite: Dict[str, Any],
    user_clarifications: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Deterministically flag ungrounded numbers/metrics or altered job metadata."""
    flags: List[str] = []

    allowed_corpus = "\n".join([
        original_resume_text or "",
        json.dumps(original_parsed_resume or {}, default=str),
        json.dumps(user_clarifications or {}, default=str),
    ]).replace(",", "")
    allowed_numbers = set(re.findall(r"\d+(?:\.\d+)?", allowed_corpus))

    candidate_texts: List[Tuple[str, str]] = []
    if draft_rewrite.get("professional_summary"):
        candidate_texts.append(("professional_summary", str(draft_rewrite["professional_summary"])))

    orig_exps = original_parsed_resume.get("experience", [])
    for item in draft_rewrite.get("experience_updates", []):
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        if not isinstance(idx, int) or idx < 0 or idx >= len(orig_exps):
            flags.append(f"Experience update references invalid index '{idx}'.")
            continue
        candidate_texts.append((f"experience[{idx}]", str(item.get("description", ""))))

    orig_projs = original_parsed_resume.get("projects", [])
    for item in draft_rewrite.get("project_updates", []):
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        if not isinstance(idx, int) or idx < 0 or idx >= len(orig_projs):
            flags.append(f"Project update references invalid index '{idx}'.")
            continue
        candidate_texts.append((f"projects[{idx}]", str(item.get("description", ""))))

    for location, text_block in candidate_texts:
        for claim in QUANTIFIED_CLAIM_PATTERN.findall(text_block):
            nums_in_claim = re.findall(r"\d+(?:\.\d+)?", claim.replace(",", ""))
            for num in nums_in_claim:
                if num not in allowed_numbers:
                    flags.append(
                        f"Ungrounded metric '{claim.strip()}' in {location}: "
                        "numeric value not present in original resume or verified clarifications."
                    )

    return flags


def apply_verified_rewrite(
    working_parsed: Dict[str, Any],
    draft_rewrite: Dict[str, Any],
    user_clarifications: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Apply critic-approved description rewrites without mutating immutable resume facts."""
    updated = copy.deepcopy(working_parsed)
    changes: List[str] = []

    new_summary = str(draft_rewrite.get("professional_summary") or "").strip()
    if new_summary and new_summary != str(updated.get("professional_summary") or "").strip():
        updated["professional_summary"] = new_summary
        changes.append("Updated Professional Summary for clearer role positioning and ATS keywords.")

    exps = updated.get("experience", [])
    for item in draft_rewrite.get("experience_updates", []):
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        new_desc = str(item.get("description") or "").strip()
        if isinstance(idx, int) and 0 <= idx < len(exps) and isinstance(exps[idx], dict) and new_desc:
            if new_desc != str(exps[idx].get("description") or "").strip():
                exps[idx]["description"] = new_desc
                label = exps[idx].get("job_title") or exps[idx].get("company") or f"Role #{idx + 1}"
                changes.append(f"Refined bullet points for experience '{label}'.")

    projs = updated.get("projects", [])
    for item in draft_rewrite.get("project_updates", []):
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        new_desc = str(item.get("description") or "").strip()
        if isinstance(idx, int) and 0 <= idx < len(projs) and isinstance(projs[idx], dict) and new_desc:
            if new_desc != str(projs[idx].get("description") or "").strip():
                projs[idx]["description"] = new_desc
                label = projs[idx].get("title") or f"Project #{idx + 1}"
                changes.append(f"Strengthened project description for '{label}'.")

    # Add skills verified explicitly via HITL clarifications if mentioned cleanly
    if user_clarifications:
        existing_skills_norm = {normalize_skill(str(s)) for s in updated.get("skills", [])}
        for topic in user_clarifications:
            ans = str(user_clarifications[topic] or "").strip()
            if ans and topic.strip() and normalize_skill(topic) not in existing_skills_norm:
                # Only append if the user confirmed using it rather than replying 'no'
                if not re.match(r"^(no|none|haven't|never|not used)\b", ans.lower()):
                    updated.setdefault("skills", []).append(topic.strip())
                    existing_skills_norm.add(normalize_skill(topic))
                    changes.append(f"Added HITL-verified skill '{topic.strip()}' from candidate clarification.")

    return updated, changes


# ---------------------------------------------------------------------------
# Groq Native Function-Calling Tool Definitions & Dispatcher
# ---------------------------------------------------------------------------

PLANNER_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_pillar_breakdown",
            "description": "Inspect the current 5 ATS component scores and point deficits to prioritize edits.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_jd_skill_gaps",
            "description": "Inspect missing JD keywords, semantic similarity, skills gap, and unvalidated skills.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_candidate_evidence",
            "description": "Search the candidate's parsed projects and experience for evidence of a specific skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "description": "Skill or technology name to look up across projects/experience.",
                    }
                },
                "required": ["skill"],
            },
        },
    },
]


def build_planner_tool_executor(state: Dict[str, Any]):
    """Create a stateful tool dispatcher bound to the current AgentState."""

    def _execute(tool_name: str, args: Dict[str, Any]) -> Any:
        eval_data = state.get("current_evaluation") or {}

        if tool_name == "inspect_pillar_breakdown":
            return {
                "ats_score": eval_data.get("ats_score", 0.0),
                "target_score": state.get("target_score", 85.0),
                "pillar_gaps": eval_data.get("pillar_gaps", []),
                "history_insights": state.get("history_insights", []),
            }

        if tool_name == "inspect_jd_skill_gaps":
            jd = eval_data.get("jd_comparison") or {}
            svd = eval_data.get("skill_validation_details") or {}
            return {
                "match_percentage": jd.get("match_percentage", 0.0),
                "semantic_similarity": jd.get("semantic_similarity", 0.0),
                "missing_keywords": jd.get("missing_keywords", [])[:15],
                "skills_gap": jd.get("skills_gap", [])[:12],
                "unvalidated_skills": svd.get("unvalidated", [])[:15],
                "validation_pct": svd.get("validation_pct", 0.0),
            }

        if tool_name == "inspect_candidate_evidence":
            skill = str(args.get("skill", "")).strip()
            norm = normalize_skill(skill)
            parsed = state.get("working_parsed_resume") or {}
            matches: List[Dict[str, str]] = []

            for idx, exp in enumerate(parsed.get("experience", [])):
                if not isinstance(exp, dict):
                    continue
                blob = f"{exp.get('job_title', '')} {exp.get('description', '')}".lower()
                if skill.lower() in blob or (norm and norm in blob):
                    matches.append({
                        "section": f"experience[{idx}]",
                        "title": str(exp.get("job_title") or exp.get("company") or ""),
                    })

            for idx, proj in enumerate(parsed.get("projects", [])):
                if not isinstance(proj, dict):
                    continue
                blob = f"{proj.get('title', '')} {proj.get('description', '')} {' '.join(proj.get('technologies', []))}".lower()
                if skill.lower() in blob or (norm and norm in blob):
                    matches.append({
                        "section": f"projects[{idx}]",
                        "title": str(proj.get("title") or ""),
                    })

            return {
                "skill": skill,
                "found_in_evidence": len(matches) > 0,
                "matches": matches,
            }

        return {"error": f"Unknown tool: {tool_name}"}

    return _execute
