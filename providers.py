"""Providers: ONLY the Groq and Gemini models and one function to start each. Nothing else lives here.

chat.py imports these and does everything else:
building the history, sending it, retries, errors, the model menu and the UI.
"""
import os
import threading

from dotenv import load_dotenv

load_dotenv()

TIMEOUT = 45    # seconds one single request may take (set on both clients)

# provider key -> label, env var that holds its API key, and its models.
# A model without "enabled": True shows greyed out as "Soon".
# Gemini models may also carry thinking_budget (Gemini 3) or thinking_level (Gemini 4: LOW/MEDIUM/HIGH/XHIGH).
LLMS = {
    "groq": {"label": "Groq", "env": "GROQ_API_KEY", "models": [
        {"id": "openai/gpt-oss-120b",     "label": "GPT-OSS 120B", "enabled": True},
        {"id": "openai/gpt-oss-20b", "label": "GPT-OSS 20B", "enabled": True},
        {"id": "openai/gpt-oss-safeguard-20b",    "label": "GPT-OSS Safeguard 20B", "enabled": True},
        {"id": "qwen/qwen3.8-27b",            "label": "qwen3.8-27b", "enabled": True},
    ]},
    "gemini": {"label": "Gemini", "env": "GEMINI_API_KEY", "models": [
        {"id": "gemini-3.5-flash-lite",       "label": "3.5 Flash Lite",    "enabled": True},
        {"id": "gemini-3.1-pro-preview", "label": "3.1 Pro" },
        {"id": "gemini-4-hydrogen",      "label": "4.0 Hydrogen", "thinking_level": "LOW"},
    ]},
}


# ---------------------------------------------------------------
# Groq
# ---------------------------------------------------------------
_groq = None
_groq_lock = threading.Lock()


def groq_client():
    """The Groq client. Created once (thread-safe), the first time it is needed."""
    global _groq
    if _groq is None:
        with _groq_lock:
            if _groq is None:
                key = os.getenv(LLMS["groq"]["env"])
                if not key:
                    raise RuntimeError("GROQ_API_KEY is not set (put it in your .env file)")
                from groq import Groq
                _groq = Groq(api_key=key, timeout=TIMEOUT, max_retries=0)   # chat.py does the retrying
    return _groq


# ---------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------
_gemini = None
_gemini_lock = threading.Lock()


def gemini_client():
    """The Gemini client. Created once (thread-safe), the first time it is needed."""
    global _gemini
    if _gemini is None:
        with _gemini_lock:
            if _gemini is None:
                key = os.getenv(LLMS["gemini"]["env"])
                if not key:
                    raise RuntimeError("GEMINI_API_KEY is not set (put it in your .env file)")
                from google import genai
                from google.genai import types
                _gemini = genai.Client(
                    api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT * 1000))   # milliseconds
    return _gemini