import unittest
from unittest.mock import patch

import numpy as np
import spacy

from backend.utils.matching import normalize_skill, fuzzy_match_keywords
from backend.services.ats_scorer import (
    calculate_overall_score,
    check_grammar_and_spelling,
    detect_location_info,
)
from backend.services.feedback_engine import analyze_issues
from backend.services.recommendation_engine import (
    format_recommendations_for_api,
    generate_all_recommendations,
    get_recommendation_summary,
)
from backend.services.report_generator import generate_html_reports
from backend.services.resume_analyzer import analyze_full_resume
from backend.utils.file_utils import (
    get_default_grammar_results,
    get_default_location_results,
    get_default_skill_validation_results,
)


class _DummyEmbedder:
    def encode(self, text: str, convert_to_tensor: bool = False):
        vec = np.zeros(32, dtype=np.float32)
        for word in (text or "").lower().split():
            vec[hash(word) % 32] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

class TestATSBasic(unittest.TestCase):
    def test_normalize_skill(self):
        self.assertEqual(normalize_skill("react.js"), "react")
        self.assertEqual(normalize_skill("reactjs"), "react")
        self.assertEqual(normalize_skill("k8s"), "kubernetes")
        self.assertEqual(normalize_skill("golang"), "go")
        self.assertEqual(normalize_skill("Python"), "python")

    def test_fuzzy_match_keywords(self):
        resume_kw = ["Python", "FastAPI", "PostgreSQL", "Docker"]
        jd_kw = ["python", "docker", "kubernetes", "fastapi"]
        
        result = fuzzy_match_keywords(resume_kw, jd_kw, threshold=80)
        self.assertIn("docker", result["matched"])
        self.assertIn("fastapi", result["matched"])
        self.assertIn("python", result["matched"])
        self.assertIn("kubernetes", result["missing"])

    def test_calculate_overall_score_structure(self):
        dummy_parsed = {
            "experience": [{"job_title": "Software Engineer", "description": "Built APIs with FastAPI and Docker."}],
            "education": [{"degree": "B.Tech", "institution": "XYZ University"}],
            "skills": ["Python", "FastAPI", "Docker", "SQL"],
            "professional_summary": "Full-stack engineer with 3 years experience building APIs.",
            "projects": [{"title": "ATS Scorer", "description": "Built full stack ATS tool."}],
        }
        dummy_text = "Software Engineer with Python, FastAPI, Docker. Built APIs, handling 500+ requests/sec."

        score_res = calculate_overall_score(
            text=dummy_text,
            parsed_resume=dummy_parsed,
            skills=["Python", "FastAPI", "Docker", "SQL"],
            keywords=["Python", "FastAPI", "Docker", "API"],
            action_verbs=["Built", "Developed"],
            skill_validation_results=get_default_skill_validation_results(),
            grammar_results=get_default_grammar_results(),
            location_results=get_default_location_results(),
        )

        self.assertIn("overall_score", score_res)
        self.assertTrue(0 <= score_res["overall_score"] <= 100)
        self.assertIn("formatting_score", score_res)
        self.assertIn("keywords_score", score_res)
        self.assertIn("content_score", score_res)
        self.assertIn("skill_validation_score", score_res)
        self.assertIn("ats_compatibility_score", score_res)

    def test_feedback_engine_catches_education_skills_location_grammar_and_jd_gaps(self):
        nlp = spacy.blank("en")
        resume_text = (
            "John Doe\n"
            "123 Main Street, Austin, TX 78701\n"
            "Responsible for teh backend scripts; improved speed by 20%.\n"
        )
        parsed_resume = {
            "professional_summary": "",
            "skills": ["Python"],
            "experience": [{"job_title": "Intern", "description": "Worked on scripts\nMaintained logs"}],
            "education": [],
            "projects": [],
        }
        loc_results = detect_location_info(resume_text, nlp)
        gram_results = check_grammar_and_spelling(resume_text, nlp)
        self.assertEqual(loc_results["privacy_risk"], "high")
        self.assertGreater(gram_results["total_errors"], 0)

        issues = analyze_issues(
            resume_text=resume_text,
            parsed_resume=parsed_resume,
            skills=["Python"],
            projects=[],
            action_verbs=[],
            skill_validation={"validated_skills": [], "unvalidated_skills": ["Python"]},
            scores={"formatting_score": 8.0},
            contact_info={"email": None, "phone": None, "linkedin": None},
            location_results=loc_results,
            jd_comparison={
                "match_percentage": 25.0,
                "missing_keywords": ["Docker", "Kubernetes", "PostgreSQL"],
            },
            grammar_results=gram_results,
        )
        titles = {issue.issue_title for issue in issues}
        self.assertIn("Missing Education Section", titles)
        self.assertIn("Missing or Weak Skills Section", titles)
        self.assertIn("Bullet Points Lack Strong Action Verbs", titles)
        self.assertIn("Location Privacy & ATS Compatibility Risk", titles)
        self.assertIn("Missing Target Job Description Keywords", titles)
        self.assertIn("Grammar, Spelling, or Weak Phrasing Issues", titles)

    def test_recommendation_engine_prioritizes_and_formats(self):
        bundle = generate_all_recommendations(
            skill_validation_results={"unvalidated_skills": ["Docker", "Redis"], "validation_percentage": 0.3},
            grammar_results=check_grammar_and_spelling("Responsible for teh databse scripts."),
            location_results={
                "privacy_risk": "high",
                "detected_locations": [{"type": "zip", "text": "78701"}],
            },
            score_results={"formatting_score": 10.0},
            sections={"experience": "Intern at Acme Corp working on APIs", "education": "", "skills": "Python", "summary": "", "projects": ""},
            keyword_analysis={"missing_keywords": ["Kubernetes", "AWS"], "skills_gap": ["Terraform"], "match_percentage": 35.0},
        )
        formatted = format_recommendations_for_api(bundle)
        summary = get_recommendation_summary(bundle)
        self.assertGreater(len(formatted), 0)
        self.assertEqual(formatted[0]["priority_value"], "critical")
        self.assertIn("recommendation(s)", summary)

    @patch("backend.services.resume_analyzer.parse_job_description")
    @patch("backend.services.resume_analyzer.parse_resume")
    def test_analyze_full_resume_wires_all_features(self, mock_parse_resume, mock_parse_jd):
        mock_parse_resume.return_value = {
            "name": "Jane Doe",
            "email": "jane@example.com",
            "phone": "555-0100",
            "linkedin": None,
            "github": None,
            "professional_summary": "",
            "skills": ["Python"],
            "experience": [{"job_title": "Developer", "company": "Acme", "duration_months": 12, "description": "Wrote backend code"}],
            "education": [],
            "certifications": [],
            "projects": [],
            "action_verbs": [],
            "keywords": ["Python"],
        }
        mock_parse_jd.return_value = {
            "job_title": "Backend Engineer",
            "required_skills": ["Python", "FastAPI", "Docker"],
            "preferred_skills": ["PostgreSQL"],
            "keywords": ["Python", "FastAPI", "Docker", "PostgreSQL"],
        }

        result = analyze_full_resume(
            resume_text="Jane Doe\n123 Oak Street, Austin, TX 78701\nResponsible for teh python backend.",
            nlp=spacy.blank("en"),
            embedder=_DummyEmbedder(),
            job_description="Need Python, FastAPI, Docker, PostgreSQL engineer.",
        )
        self.assertGreater(len(result["detailed_feedback"]), 0)
        self.assertGreater(len(result["recommendations"]), 0)
        self.assertTrue(result["recommendation_summary"])
        self.assertGreater(result["estimated_improvement"], 0.0)
        self.assertGreater(len(result["suggestions"]), 0)
        self.assertGreater(len(result["critical_issues"]), 0)
        self.assertGreater(result["grammar_results"]["total_errors"], 0)
        self.assertEqual(result["location_results"]["privacy_risk"], "high")
        self.assertGreater(len(result["warnings"]), 0)
        self.assertEqual(result["job_title"], "Backend Engineer")

        html_docs = generate_html_reports(result)
        self.assertIn("Prioritized Action Plan", html_docs["recommendations"])
        self.assertNotIn('0 &nbsp;<span class="tag-ok">CLEAN</span>', html_docs["skill_report"])

    def test_grammar_checker_detects_typos_and_passive_phrases(self):
        res = check_grammar_and_spelling("Responsible for teh REST APIs and and databse optimization.")
        self.assertGreaterEqual(len(res["critical_errors"]), 3)
        self.assertGreaterEqual(len(res["moderate_errors"]), 1)
        self.assertGreater(res["penalty_applied"], 0.0)

if __name__ == '__main__':
    unittest.main()
