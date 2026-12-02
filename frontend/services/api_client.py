"""
API Client for interacting with the FastAPI ATS Backend
"""

import os
from typing import Dict, Any, Optional, List
import requests

DEFAULT_BACKEND_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")


class ATSApiClient:
    def __init__(self, base_url: str = DEFAULT_BACKEND_URL):
        self.base_url = base_url.rstrip("/")

    def _get_headers(self, token: Optional[str] = None) -> Dict[str, str]:
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def check_health(self) -> Dict[str, Any]:
        """Check if FastAPI backend and models are ready."""
        try:
            resp = requests.get(f"{self.base_url}/api/v1/health", timeout=5)
            if resp.status_code == 200:
                return resp.json()
            return {"status": "error", "code": resp.status_code}
        except Exception as e:
            return {"status": "down", "error": str(e)}

    def analyze_resume(
        self,
        file_bytes: bytes,
        filename: str,
        job_description: str = "",
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Upload resume and get ATS evaluation response."""
        url = f"{self.base_url}/api/v1/analyze-resume"
        headers = self._get_headers(token)

        files = {"resume": (filename, file_bytes)}
        data = {"job_description": job_description}

        resp = requests.post(url, files=files, data=data, headers=headers, timeout=120)
        if resp.status_code == 200:
            return resp.json()
        
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except Exception:
            pass
        raise RuntimeError(f"Analysis failed (HTTP {resp.status_code}): {detail}")

    def get_history(self, token: str) -> List[Dict[str, Any]]:
        """Fetch analysis history for authenticated user."""
        url = f"{self.base_url}/api/v1/history"
        headers = self._get_headers(token)
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        return []

    def delete_history_entry(self, analysis_id: str, token: str) -> bool:
        """Delete historical entry by ID."""
        url = f"{self.base_url}/api/v1/history/{analysis_id}"
        headers = self._get_headers(token)
        resp = requests.delete(url, headers=headers, timeout=15)
        return resp.status_code == 200

    def generate_pdf(self, analysis_data: Dict[str, Any], token: Optional[str] = None) -> bytes:
        """Generate PDF report bytes from analysis response."""
        url = f"{self.base_url}/api/v1/generate-pdf"
        headers = self._get_headers(token)
        headers["Content-Type"] = "application/json"

        resp = requests.post(url, json=analysis_data, headers=headers, timeout=45)
        if resp.status_code == 200:
            return resp.content
        raise RuntimeError(f"Failed to generate PDF: {resp.text}")

    def get_history_pdf(self, analysis_id: str, token: str) -> bytes:
        """Fetch PDF for a saved history entry."""
        url = f"{self.base_url}/api/v1/history/{analysis_id}/pdf"
        headers = self._get_headers(token)
        resp = requests.get(url, headers=headers, timeout=45)
        if resp.status_code == 200:
            return resp.content
        raise RuntimeError(f"Failed to load history PDF: {resp.text}")

    def optimize_resume(
        self,
        resume_text: str,
        parsed_resume: Dict[str, Any],
        job_description: str = "",
        user_clarifications: Optional[Dict[str, str]] = None,
        target_score: float = 85.0,
        max_iterations: int = 2,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the cyclic multi-agent resume optimizer against the FastAPI backend."""
        url = f"{self.base_url}/api/v1/optimize-resume"
        headers = self._get_headers(token)
        headers["Content-Type"] = "application/json"

        payload = {
            "resume_text": resume_text,
            "parsed_resume": parsed_resume,
            "job_description": job_description,
            "user_clarifications": user_clarifications or {},
            "target_score": target_score,
            "max_iterations": max_iterations,
        }

        resp = requests.post(url, json=payload, headers=headers, timeout=180)
        if resp.status_code == 200:
            return resp.json()

        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except Exception:
            pass
        raise RuntimeError(f"Optimization failed (HTTP {resp.status_code}): {detail}")

