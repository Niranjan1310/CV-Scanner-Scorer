import json
import unittest
from unittest.mock import patch

import numpy as np
import spacy
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agents.optimizer_graph import ResumeOptimizerGraph
from backend.agents.tools import render_resume_text, verify_factual_grounding
from backend.api.routes import router


class _DummyEmbedder:
    """Fast deterministic embedding mock based on character trigram hashing."""

    def encode(self, text: str, convert_to_tensor: bool = False):
        vec = np.zeros(64, dtype=np.float32)
        cleaned = (text or "").lower()
        for word in cleaned.split():
            vec[hash(word) % 64] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class TestAgenticOptimizer(unittest.TestCase):
    def setUp(self):
        self.nlp = spacy.blank("en")
        self.embedder = _DummyEmbedder()
        self.sample_parsed = {
            "name": "Jane Doe",
            "email": "jane@example.com",
            "phone": "555-0100",
            "linkedin": "https://linkedin.com/in/janedoe",
            "github": "https://github.com/janedoe",
            "professional_summary": "Developer working on web backends.",
            "skills": ["Python", "FastAPI", "Docker", "PostgreSQL", "Redis"],
            "experience": [
                {
                    "job_title": "Backend Engineer",
                    "company": "Acme Corp",
                    "start_date": "Jan 2023",
                    "end_date": "Present",
                    "duration_months": 24,
                    "description": "Worked on Python services and REST endpoints.",
                }
            ],
            "education": [{"degree": "B.Tech CS", "institution": "State University", "year": "2022"}],
            "certifications": [],
            "projects": [
                {
                    "title": "Resume Scorer",
                    "technologies": ["Python", "FastAPI"],
                    "description": "Created an API for resume parsing.",
                }
            ],
            "action_verbs": ["worked", "created"],
            "keywords": ["Python", "REST", "API"],
        }
        self.sample_text = render_resume_text(self.sample_parsed)

    def test_verify_factual_grounding_catches_fabricated_metrics(self):
        bad_draft = {
            "professional_summary": "Senior engineer who reduced latency by 47% for 500k users.",
            "experience_updates": [{"index": 0, "description": "Saved $250K annually."}],
            "project_updates": [],
        }
        flags = verify_factual_grounding(self.sample_text, self.sample_parsed, bad_draft)
        self.assertTrue(any("47%" in f for f in flags))
        self.assertTrue(any("500k users" in f for f in flags))
        self.assertTrue(any("$250K" in f for f in flags))

        # When verified via HITL user clarification, grounded metrics are allowed
        clarifications = {"Metrics": "Reduced latency by 47% across our staging cluster."}
        flags_after = verify_factual_grounding(
            self.sample_text,
            self.sample_parsed,
            {"professional_summary": "Reduced latency by 47%.", "experience_updates": [], "project_updates": []},
            user_clarifications=clarifications,
        )
        self.assertEqual(flags_after, [])

    @patch("backend.agents.optimizer_graph.parse_job_description")
    @patch("backend.agents.optimizer_graph.call_groq_json")
    @patch("backend.agents.optimizer_graph.call_groq_with_tools")
    def test_reflection_loop_rejects_hallucination_then_improves_score(
        self, mock_with_tools, mock_json, mock_parse_jd
    ):
        mock_parse_jd.return_value = {
            "job_title": "Backend Engineer",
            "required_skills": ["Python", "FastAPI", "Docker", "PostgreSQL"],
            "preferred_skills": ["Redis"],
            "keywords": ["Python", "FastAPI", "Docker", "PostgreSQL", "REST APIs"],
        }
        mock_with_tools.return_value = {
            "content": json.dumps({
                "priority_pillars": ["content", "skill_validation"],
                "strategy": "Add strong action verbs and explicitly highlight Docker and PostgreSQL in project evidence.",
                "target_sections": ["professional_summary", "experience", "projects"],
                "verified_skills_to_highlight": ["Docker", "PostgreSQL"],
                "clarification_questions": [
                    {"topic": "Redis", "question": "Have you used Redis for caching or queues?"}
                ],
            }),
            "tool_trace": [{"tool": "inspect_pillar_breakdown", "arguments": {}, "output": {}}],
            "model": "mock-model",
        }

        # Sequence of call_groq_json responses:
        # 1. Rewriter attempt 1 (contains hallucinated 90%)
        # 2. Critic attempt 1 (rejects)
        # 3. Rewriter attempt 2 (clean grounded rewrite highlighting Docker/PostgreSQL)
        # 4. Critic attempt 2 (approves)
        mock_json.side_effect = [
            {
                "professional_summary": "Backend Engineer who increased throughput by 90% with Python and FastAPI.",
                "experience_updates": [],
                "project_updates": [],
                "rationale": "Attempt 1",
            },
            {
                "approved": False,
                "issues": ["Invented unverified '90%' throughput improvement."],
                "feedback": "Remove unverified percentage '90%'.",
            },
            {
                "professional_summary": (
                    "Backend Engineer experienced in designing and deploying scalable Python and FastAPI REST APIs "
                    "with PostgreSQL and Docker."
                ),
                "experience_updates": [
                    {
                        "index": 0,
                        "description": (
                            "• Architected Python and FastAPI REST APIs backed by PostgreSQL.\n"
                            "• Containerized microservices with Docker and automated deployment checks.\n"
                            "• Collaborated with engineering teammates to standardize API error handling."
                        ),
                    }
                ],
                "project_updates": [
                    {
                        "index": 0,
                        "description": (
                            "• Engineered an ATS Resume Scorer API using Python, FastAPI, PostgreSQL, and Docker.\n"
                            "• Implemented structured extraction and modular validation pipelines."
                        ),
                    }
                ],
                "rationale": "Grounded bullets using Docker and PostgreSQL from candidate's existing skills.",
            },
            {
                "approved": True,
                "issues": [],
                "feedback": "",
            },
        ]

        graph = ResumeOptimizerGraph(embedder=self.embedder, nlp=self.nlp)
        result = graph.run({
            "user_id": "guest",
            "original_resume_text": self.sample_text,
            "original_parsed_resume": self.sample_parsed,
            "job_description": "Seeking Backend Engineer skilled in Python, FastAPI, Docker, PostgreSQL, Redis.",
            "target_score": 95.0,
            "max_iterations": 1,
        })

        self.assertTrue(result["hallucination_guardrail_passed"])
        self.assertEqual(result["iterations_completed"], 1)
        self.assertGreater(result["final_score"], result["initial_score"])
        self.assertEqual(len(result["score_trajectory"]), 2)
        statuses = [s["status"] for s in result["agent_trace"]]
        self.assertIn("rejected", statuses)
        self.assertIn("approved", statuses)
        self.assertTrue(any("Redis" in q for q in result["clarification_questions"]))

    @patch("backend.agents.optimizer_graph.call_groq_json")
    @patch("backend.agents.optimizer_graph.call_groq_with_tools")
    def test_optimize_endpoint_contract(self, mock_with_tools, mock_json):
        mock_with_tools.return_value = {
            "content": json.dumps({
                "priority_pillars": ["content"],
                "strategy": "Improve action verbs.",
                "target_sections": ["experience"],
                "verified_skills_to_highlight": ["Docker"],
                "clarification_questions": [],
            }),
            "tool_trace": [],
            "model": "mock-model",
        }
        mock_json.side_effect = [
            {
                "professional_summary": "Backend Engineer specializing in Python, FastAPI, and Docker.",
                "experience_updates": [
                    {"index": 0, "description": "• Engineered Python FastAPI REST services with Docker."}
                ],
                "project_updates": [],
                "rationale": "Added action verbs.",
            },
            {"approved": True, "issues": [], "feedback": ""},
        ]

        test_app = FastAPI()
        test_app.include_router(router)
        test_app.state.nlp = self.nlp
        test_app.state.embedder = self.embedder

        client = TestClient(test_app)
        resp = client.post(
            "/api/v1/optimize-resume",
            headers={"Authorization": "Bearer dev-guest-token"},
            json={
                "resume_text": self.sample_text,
                "parsed_resume": self.sample_parsed,
                "job_description": "",
                "target_score": 95.0,
                "max_iterations": 1,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("initial_score", body)
        self.assertIn("final_score", body)
        self.assertIn("agent_trace", body)
        self.assertTrue(body["hallucination_guardrail_passed"])


if __name__ == "__main__":
    unittest.main()
