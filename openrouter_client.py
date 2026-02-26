"""
OpenRouter API Client
─────────────────────
Wraps the OpenAI Python SDK to communicate with OpenRouter's API.

OpenRouter is accessed via the OpenAI-compatible endpoint:
    https://openrouter.ai/api/v1

The `openai` package is the officially recommended SDK by OpenRouter.
We simply point it at OpenRouter's base URL and supply an OpenRouter API key.

Docs: https://openrouter.ai/docs/quickstart
"""

from __future__ import annotations

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── OpenRouter base URL ─────────────────────────────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_client(api_key: str | None = None) -> OpenAI:
    """
    Return an OpenAI client configured for OpenRouter.

    Parameters
    ----------
    api_key : str | None
        OpenRouter API key.  Falls back to the OPENROUTER_API_KEY env var.

    Returns
    -------
    OpenAI
        A client instance ready to call OpenRouter models.
    """
    key = api_key or os.getenv("OPENROUTER_API_KEY", "")
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
    )


def query_model(
    client: OpenAI,
    model_id: str,
    prompt: str,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    max_tokens: int = 512,
) -> str:
    """
    Send a single-turn prompt to a model via OpenRouter and return the text.

    Parameters
    ----------
    client : OpenAI
        An OpenAI client already configured for OpenRouter.
    model_id : str
        The OpenRouter model identifier, e.g. ``"openai/gpt-4o"``.
    prompt : str
        The user prompt to send.
    temperature : float
        Sampling temperature (clamped to ≥0.01 by the caller).
    top_k : int | None
        If set, passed via ``extra_body`` (OpenRouter extension).
    top_p : float | None
        Nucleus sampling threshold.
    max_tokens : int
        Maximum number of tokens to generate.

    Returns
    -------
    str
        The model's response text, or an ``[ERROR] …`` string on failure.
    """
    extra_body: dict = {}
    if top_k is not None:
        extra_body["top_k"] = top_k

    kwargs: dict = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        kwargs["top_p"] = top_p
    if extra_body:
        kwargs["extra_body"] = extra_body

    try:
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content
    except Exception as e:
        return f"[ERROR] {e}"
