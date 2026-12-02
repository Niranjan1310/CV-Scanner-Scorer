import os
import json 
import re
import logging
from typing import Any, Callable, Dict, List, Optional

from groq import Groq
from backend.core.config import GROQ_API_KEY, GROQ_MODEL

logger=logging.getLogger('ats_resume_scorer')

_client=None
_cached_active_models: List[str] = []

def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = (GROQ_API_KEY or os.getenv('GROQ_API_KEY', '')).strip()

        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set in .env")

        if api_key.startswith("xai-"):
            raise ValueError(
                "Detected an xAI (Grok) key starting with 'xai-'. "
                "This project uses Groq Cloud (https://console.groq.com) running Llama 3. "
                "Please get a free Groq key starting with 'gsk_' at https://console.groq.com/keys "
                "and set GROQ_API_KEY=gsk_... in your .env file."
            )
        _client = Groq(api_key=api_key)
    return _client

RESUME_SYSTEM_PROMPT = (
    "You are a resume parser. Extract information from the resume "
    "and return ONLY a valid JSON object. No explanation, no markdown."
)

RESUME_USER_PROMPT = """Extract the following from this resume and return as JSON:
{{
  "name": "full name",
  "email": "email address",
  "phone": "phone number",
  "linkedin": "LinkedIn URL if present, otherwise null",
  "github": "GitHub URL if present, otherwise null",
  "professional_summary": "the full text of the Summary, Profile, About Me, Objective, or Professional Summary section at the top of the resume. Copy the ENTIRE paragraph exactly as written. If no such section exists, return an empty string.",
  "skills": ["list", "of", "skills"],
  "experience": [
    {{
      "job_title": "",
      "company": "",
      "start_date": "",
      "end_date": "",
      "duration_months": 0,
      "description": ""
    }}
  ],
  "education": [
    {{
      "degree": "",
      "institution": "",
      "year": ""
    }}
  ],
  "certifications": ["list of certifications"],
  "projects": [
    {{
      "title": "project name",
      "description": "what the project does and how it was built",
      "technologies": ["tech", "used"]
    }}
  ],
  "action_verbs": ["strong action verbs used in bullet points, e.g. developed, implemented, designed"],
  "keywords": ["important keywords and phrases from the resume for ATS matching"]
}}

Important instructions:
- For duration_months, calculate the number of months between start_date and end_date. If end_date is "Present" or "Current", calculate from start_date to now.
- For skills, extract ALL technical and soft skills mentioned anywhere in the resume.
- For action_verbs, find verbs that start bullet points or describe achievements.
- For keywords, extract noun phrases and technical terms relevant to ATS matching.
- Return ONLY valid JSON. No markdown code fences, no explanation.

Resume Text:
{raw_text}"""

def _get_active_models(client: Groq) -> List[str]:
    """Dynamically query Groq API for currently active models on this account."""
    global _cached_active_models
    if _cached_active_models:
        return _cached_active_models

    try:
        models_data = client.models.list().data
        active = []
        for m in models_data:
            mid = m.id.lower()
            # Filter out audio, vision, guardrails, and embedding models
            if any(skip in mid for skip in ['whisper', 'guard', 'safeguard', 'vision', 'tts', 'orpheus', 'embed', 'distill']):
                continue
            active.append(m.id)
        if active:
            logger.info(f"Groq API returned {len(active)} active chat models for this account: {active}")
            _cached_active_models = active
            return _cached_active_models
    except Exception as e:
        logger.warning(f"Could not fetch models dynamically from Groq: {e}")
    return []

def get_groq_client() -> Groq:
    """Return a lazily initialized singleton Groq client."""
    return _get_client()


def _candidate_models(client: Groq) -> List[str]:
    """Build ordered, deduplicated list of candidate Groq models."""
    priority_candidates = [
        GROQ_MODEL,
        'openai/gpt-oss-20b',
        'openai/gpt-oss-120b',
        'qwen/qwen3.8-27b',
        'gemma2-9b-it',
        'llama-3.1-8b-instant',
    ]

    dynamic_models = _get_active_models(client)
    combined = []
    if GROQ_MODEL:
        combined.append(GROQ_MODEL)
    combined.extend(dynamic_models)
    combined.extend(priority_candidates)

    seen = set()
    return [m for m in combined if m and not (m in seen or seen.add(m))]


def call_groq_completion(
    client: Groq,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
):
    """Call Groq chat completions with automatic model discovery and deprecation fallback."""
    models_to_try = _candidate_models(client)
    fallback_indicators = [
        'model_not_found', 'model_decommissioned', '404', '400',
        'does not exist', 'no longer supported', 'not found',
        'deprecated', 'rate_limit', '429', 'overloaded', 'tool_use_failed',
    ]

    last_error = None
    for model_name in models_to_try:
        try:
            logger.info(f"Attempting Groq call with model: '{model_name}'")
            kwargs: Dict[str, Any] = {
                'model': model_name,
                'messages': messages,
                'temperature': temperature,
                'max_tokens': max_tokens,
            }
            if tools:
                kwargs['tools'] = tools
                if tool_choice:
                    kwargs['tool_choice'] = tool_choice

            response = client.chat.completions.create(**kwargs)
            message = response.choices[0].message
            if message.content or getattr(message, 'tool_calls', None):
                logger.info(f"Groq call succeeded with model: '{model_name}'")
                return message, model_name
        except Exception as e:
            err_str = str(e)
            logger.warning(f"Groq model '{model_name}' failed: {err_str}")
            if model_name in _cached_active_models:
                _cached_active_models.remove(model_name)

            if any(term in err_str.lower() for term in fallback_indicators):
                last_error = e
                continue
            raise

    if last_error:
        raise last_error
    raise RuntimeError("No Groq model could be reached.")


def _call_groq(client: Groq, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    """Execute a plain system+user completion call and return text content."""
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt},
    ]
    message, _ = call_groq_completion(client, messages, temperature=temperature)
    return (message.content or '').strip()


def call_groq_json(
    system_prompt: str,
    user_prompt: str,
    validator: Optional[Callable[[dict], dict]] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Call Groq, parse JSON output with one strict retry, and apply an optional schema validator."""
    client = _get_client()
    raw_response = _call_groq(client, system_prompt, user_prompt, temperature=temperature)
    result = _try_parse_json(raw_response)

    if result is None:
        logger.warning("Groq JSON call: first attempt returned invalid JSON, retrying...")
        strict_prompt = (
            "Your previous response was not valid JSON. "
            "Return ONLY the raw JSON object, no markdown, no explanation, no code fences.\n\n"
            + user_prompt
        )
        raw_response = _call_groq(client, system_prompt, strict_prompt, temperature=0.0)
        result = _try_parse_json(raw_response)

    if result is None or not isinstance(result, dict):
        raise ValueError(
            f"Groq returned unparseable JSON response after retry. Raw response:\n{raw_response[:500]}"
        )

    return validator(result) if validator else result


def call_groq_with_tools(
    system_prompt: str,
    user_prompt: str,
    tools: List[Dict[str, Any]],
    tool_executor: Callable[[str, Dict[str, Any]], Any],
    max_tool_rounds: int = 4,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Run a Groq tool-calling loop and return both final text and tool execution trace."""
    client = _get_client()
    messages: List[Dict[str, Any]] = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt},
    ]
    tool_trace: List[Dict[str, Any]] = []
    model_used = GROQ_MODEL

    for _ in range(max_tool_rounds):
        message, model_used = call_groq_completion(
            client,
            messages=messages,
            tools=tools,
            tool_choice='auto',
            temperature=temperature,
        )
        tool_calls = getattr(message, 'tool_calls', None) or []

        if not tool_calls:
            return {
                'content': (message.content or '').strip(),
                'tool_trace': tool_trace,
                'model': model_used,
            }

        assistant_msg: Dict[str, Any] = {
            'role': 'assistant',
            'content': message.content or '',
            'tool_calls': [
                {
                    'id': tc.id,
                    'type': 'function',
                    'function': {
                        'name': tc.function.name,
                        'arguments': tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_msg)

        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                fn_args = {}

            tool_output = tool_executor(fn_name, fn_args)
            serialized = json.dumps(tool_output, default=str)
            tool_trace.append({
                'tool': fn_name,
                'arguments': fn_args,
                'output': tool_output,
            })
            messages.append({
                'role': 'tool',
                'tool_call_id': tc.id,
                'name': fn_name,
                'content': serialized[:6000],
            })

    # Final synthesis turn without further tools
    final_msg, model_used = call_groq_completion(client, messages=messages, temperature=temperature)
    return {
        'content': (final_msg.content or '').strip(),
        'tool_trace': tool_trace,
        'model': model_used,
    }

def _try_parse_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = text.strip()

    # Remove any <think>...</think> reasoning tags
    cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.DOTALL).strip()

    # Direct parse attempt
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences if present
    fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', cleaned)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Extract JSON object between first { and last }
    first_brace = cleaned.find('{')
    last_brace = cleaned.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        snippet = cleaned[first_brace:last_brace + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            pass

    return None
    
def parse_resume(raw_text: str) -> Dict:
    prompt = RESUME_USER_PROMPT.format(raw_text=raw_text)
    return call_groq_json(
        RESUME_SYSTEM_PROMPT,
        prompt,
        validator=_validate_resume_result,
    )
    
JD_SYSTEM_PROMPT = (
    "You are a job description parser. Extract information and "
    "return ONLY a valid JSON object. No explanation, no markdown."
)

JD_USER_PROMPT = """Extract the following from this job description and return as JSON:
{{
  "job_title": "",
  "required_skills": ["list of must-have skills"],
  "preferred_skills": ["list of nice-to-have skills"],
  "experience_required": "",
  "education_required": "",
  "key_responsibilities": ["list of responsibilities"],
  "keywords": ["important keywords and phrases for ATS matching"]
}}

Important instructions:
- required_skills: skills explicitly stated as required or must-have.
- preferred_skills: skills stated as preferred, nice-to-have, or bonus.
- keywords: extract ALL important terms an ATS system would match against,
  including skills, technologies, certifications, and domain terms.
- Return ONLY valid JSON. No markdown code fences, no explanation.

Job Description Text:
{raw_text}"""

def parse_job_description(raw_text: str) -> Dict:
    prompt = JD_USER_PROMPT.format(raw_text=raw_text)
    return call_groq_json(
        JD_SYSTEM_PROMPT,
        prompt,
        validator=_validate_jd_result,
    )

#it will make sure, that the parse json has all the valid fields we expect
def _validate_jd_result(result: dict) -> dict:
    
    defaults = {
        "job_title": "",
        "required_skills": [],
        "preferred_skills": [],
        "experience_required": "",
        "education_required": "",
        "key_responsibilities": [],
        "keywords": [],
    }

    for key, default in defaults.items():
        if key not in result or result[key] is None:
            result[key] = default
        if isinstance(default, list) and not isinstance(result[key], list):
            result[key] = default

    return result


#to make sure the parse json has all the valid json fields
def _validate_resume_result(result: dict) -> dict:

    defaults = {
        "name": "",
        "email": None,
        "phone": None,
        "linkedin": None,
        "github": None,
        "professional_summary": "",
        "skills": [],
        "experience": [],
        "education": [],
        "certifications": [],
        "projects": [],
        "action_verbs": [],
        "keywords": [],
    }
    for key, default in defaults.items():
        if key not in result or result[key] is None:
            result[key] = default
            
        # Ensure list fields are actually lists
        if isinstance(default, list) and not isinstance(result[key], list):
            result[key] = default

    #Validate experience entries
    for exp in result.get("experience", []):
        if not isinstance(exp, dict):
            continue
        exp.setdefault("job_title", "")
        exp.setdefault("company", "")
        exp.setdefault("start_date", "")
        exp.setdefault("end_date", "")
        exp.setdefault("duration_months", 0)
        exp.setdefault("description", "")
        #Ensure duration_months is an int
        try:
            exp["duration_months"] = int(exp["duration_months"])
        except (ValueError, TypeError):
            exp["duration_months"] = 0

    #Validate project entries
    for proj in result.get("projects", []):
        if not isinstance(proj, dict):
            continue
        proj.setdefault("title", "")
        proj.setdefault("description", "")
        proj.setdefault("technologies", [])

    return result


