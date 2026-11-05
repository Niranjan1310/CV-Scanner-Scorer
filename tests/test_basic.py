import unittest
from backend.utils.matching import normalize_skill, fuzzy_match_keywords
from backend.services.ats_scorer import calculate_overall_score
from backend.utils.file_utils import (
    get_default_grammar_results,
    get_default_location_results,
    get_default_skill_validation_results,
)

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

if __name__ == '__main__':
    unittest.main()
