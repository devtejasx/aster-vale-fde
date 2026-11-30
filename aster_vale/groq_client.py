"""Minimal Groq chat-completions client (OpenAI-compatible endpoint), stdlib only.

- Reads GROQ_API_KEY from the environment (never logged).
- Retries 429/5xx/timeouts with exponential backoff, honouring Retry-After.
- Returns content plus token usage so the runner can report cost.
"""
from __future__ import annotations

import json
import os
import random
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS_URL = "https://api.groq.com/openai/v1/models"


class GroqError(RuntimeError):
    pass


@dataclass
class GenerationSettings:
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    top_p: float = 1.0
    seed: Optional[int] = 7
    max_completion_tokens: int = 8000
    reasoning_effort: Optional[str] = "medium"  # only sent to reasoning models (gpt-oss, qwen3)
    json_mode: bool = True
    timeout_s: float = 120.0
    max_retries: int = 6
    backoff_base_s: float = 2.0
    backoff_cap_s: float = 60.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Completion:
    content: str
    usage: dict = field(default_factory=dict)
    model: str = ""
    attempts: int = 1
    latency_s: float = 0.0


def _api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqError("GROQ_API_KEY is not set in the environment")
    return key


def _supports_reasoning_effort(model: str) -> bool:
    m = model.lower()
    return m.startswith("openai/gpt-oss") or m.startswith("qwen/qwen3")


def _request(url: str, body: Optional[dict], timeout: float) -> tuple[int, dict, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if body is not None else "GET",
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
            "User-Agent": "aster-vale-labeler/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            payload = {"error": {"message": str(e)}}
        return e.code, dict(e.headers or {}), payload


def list_models(timeout: float = 30.0) -> list[str]:
    status, _, payload = _request(MODELS_URL, None, timeout)
    if status != 200:
        raise GroqError(f"model list failed: HTTP {status}: {payload}")
    return sorted(m["id"] for m in payload.get("data", []))


def chat(messages: list[dict], s: GenerationSettings) -> Completion:
    body: dict[str, Any] = {
        "model": s.model,
        "messages": messages,
        "temperature": s.temperature,
        "top_p": s.top_p,
        "max_completion_tokens": s.max_completion_tokens,
        "stream": False,
    }
    if s.seed is not None:
        body["seed"] = s.seed
    if s.json_mode:
        body["response_format"] = {"type": "json_object"}
    if s.reasoning_effort and _supports_reasoning_effort(s.model):
        body["reasoning_effort"] = s.reasoning_effort
        if s.model.lower().startswith("qwen/qwen3"):
            body["reasoning_format"] = "hidden"

    last_err = ""
    for attempt in range(1, s.max_retries + 1):
        t0 = time.monotonic()
        try:
            status, headers, payload = _request(GROQ_URL, body, s.timeout_s)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            status, headers, payload = 0, {}, {"error": {"message": f"network: {e}"}}
        latency = time.monotonic() - t0
        if status == 200:
            choice = payload["choices"][0]
            content = choice["message"].get("content") or ""
            return Completion(
                content=content,
                usage=payload.get("usage", {}) or {},
                model=payload.get("model", s.model),
                attempts=attempt,
                latency_s=latency,
            )
        err = payload.get("error", {}) if isinstance(payload, dict) else {}
        last_err = f"HTTP {status}: {err.get('message', payload)}"
        # Non-retryable client errors (bad request, auth, unknown model).
        if status in (400, 401, 403, 404, 413, 422) and err.get("code") != "json_validate_failed":
            raise GroqError(last_err)
        if status == 400 and err.get("code") == "json_validate_failed":
            # Model produced invalid JSON in JSON mode; a retry usually fixes it.
            pass
        wait = None
        ra = {k.lower(): v for k, v in headers.items()}.get("retry-after")
        if ra:
            try:
                wait = float(ra)
            except ValueError:
                wait = None
        if wait is None:
            wait = min(s.backoff_cap_s, s.backoff_base_s * (2 ** (attempt - 1)))
        wait += random.uniform(0, 0.5)
        if attempt < s.max_retries:
            time.sleep(wait)
    raise GroqError(f"giving up after {s.max_retries} attempts: {last_err}")


# USD per 1M tokens (input, output). Groq public pricing; verify before quoting.
PRICES_PER_M = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "meta-llama/llama-4-maverick-17b-128e-instruct": (0.20, 0.60),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "qwen/qwen3-32b": (0.29, 0.59),
    "moonshotai/kimi-k2-instruct-0905": (1.00, 3.00),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    p = PRICES_PER_M.get(model)
    if not p:
        return None
    return prompt_tokens / 1e6 * p[0] + completion_tokens / 1e6 * p[1]
