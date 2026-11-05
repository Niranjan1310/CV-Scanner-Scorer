"""
Authentication and Session Token Management
"""

import os
from typing import Optional, Dict, Any

try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False


def get_supabase_client() -> Optional[Any]:
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv("SUPABASE_KEY", "")
    if not url or not key or not SUPABASE_AVAILABLE:
        return None
    try:
        return create_client(url, key)
    except Exception:
        return None


def sign_in_with_password(email: str, password: str) -> Dict[str, Any]:
    client = get_supabase_client()
    if not client:
        return {"error": "Supabase client not configured."}
    try:
        response = client.auth.sign_in_with_password({"email": email, "password": password})
        if response.user and response.session:
            return {
                "token": response.session.access_token,
                "user_id": response.user.id,
                "email": response.user.email
            }
        return {"error": "Authentication failed"}
    except Exception as e:
        return {"error": str(e)}


def sign_up_with_password(email: str, password: str) -> Dict[str, Any]:
    client = get_supabase_client()
    if not client:
        return {"error": "Supabase client not configured."}
    try:
        response = client.auth.sign_up({"email": email, "password": password})
        if response.user:
            token = response.session.access_token if response.session else "signup_pending_verification"
            return {
                "token": token,
                "user_id": response.user.id,
                "email": response.user.email
            }
        return {"error": "Registration failed"}
    except Exception as e:
        return {"error": str(e)}

