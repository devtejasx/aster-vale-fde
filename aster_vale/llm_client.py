"""Minimal Ollama chat client (native /api/chat endpoint), stdlib only.

Server selection:
- OLLAMA_API_BASE if set (for example http://127.0.0.1:11434 or https://ollama.com);
- otherwise Ollama Cloud (https://ollama.com) when OLLAMA_API_KEY is set;
- otherwise the local Ollama app at http://127.0.0.1:11434 (no key needed).

The API key is read from the environment and never logged. Retries 429/5xx/timeouts with
exponential backoff, honouring Retry-After. Returns content plus token usage.
"""
from __future__ import annotations

import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional

from .output_schema import EXTRACTION_SCHEMA

CLOUD_API_BASE = "https://ollama.com"
LOCAL_API_BASE = "http://127.0.0.1:11434"


class LLMError(RuntimeError):
    """Any model-call failure (HTTP, quota, network); the runner turns it into a fallback record."""


@dataclass
class GenerationSettings:
    model: str = "qwen2.5:7b"
    temperature: float = 0.0
    top_p: float = 1.0
    seed: Optional[int] = 7
    max_completion_tokens: int = 4096  # Ollama num_predict (thinking + answer)
    num_ctx: int = 16384  # context window; a prompt is ~7.5K tokens, so the 4K default would truncate it
    reasoning_effort: Optional[str] = None  # Ollama "think": None = model default, "none" = off, low/medium/high for gpt-oss
    json_mode: bool = True
    structured_output: bool = True  # send the extraction JSON schema as Ollama `format` (grammar-constrained)
    timeout_s: float = 1800.0  # local CPU inference can take many minutes per call
    max_retries: int = 5
    backoff_base_s: float = 2.0
    backoff_cap_s: float = 90.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Completion:
    content: str
    usage: dict = field(default_factory=dict)
    model: str = ""
    attempts: int = 1
    latency_s: float = 0.0


def api_base() -> str:
    base = os.environ.get("OLLAMA_API_BASE", "").strip()
    if base:
        return base.rstrip("/")
    return CLOUD_API_BASE if os.environ.get("OLLAMA_API_KEY", "").strip() else LOCAL_API_BASE


def _is_local(base: str) -> bool:
    return bool(re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$", base))


def _headers() -> dict:
    h = {"Content-Type": "application/json", "User-Agent": "aster-vale-labeler/1.0"}
    key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if key and not _is_local(api_base()):
        h["Authorization"] = f"Bearer {key}"
    elif not _is_local(api_base()):
        raise LLMError("OLLAMA_API_KEY is not set in the environment (needed for a remote Ollama server)")
    return h


def _request(url: str, body: Optional[dict], timeout: float) -> tuple[int, dict, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET",
                                 headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
        except Exception:  # noqa: BLE001
            payload = {"error": raw.strip() or str(e)}
        return e.code, dict(e.headers or {}), payload


def _error_text(payload: Any) -> str:
    if isinstance(payload, dict):
        err = payload.get("error", payload)
        if isinstance(err, dict):
            return str(err.get("message", err))
        return str(err)
    return str(payload)


def list_models(timeout: float = 30.0) -> list[str]:
    status, _, payload = _request(f"{api_base()}/api/tags", None, timeout)
    if status != 200:
        raise LLMError(f"model list failed: HTTP {status}: {_error_text(payload)}")
    return sorted(m.get("model") or m.get("name") for m in payload.get("models", []))


def _think_value(model: str, effort: Optional[str]) -> Any:
    """Map reasoning_effort to Ollama's think field (levels for gpt-oss, on/off for others)."""
    if effort is None:
        return None
    if effort in ("none", "off", "false"):
        return False
    if model.lower().startswith("gpt-oss"):
        return effort
    return True


def chat(messages: list[dict], s: GenerationSettings) -> Completion:
    options: dict[str, Any] = {
        "temperature": s.temperature,
        "top_p": s.top_p,
        "num_predict": s.max_completion_tokens,
        "num_ctx": s.num_ctx,
    }
    if s.seed is not None:
        options["seed"] = s.seed
    body: dict[str, Any] = {"model": s.model, "messages": messages, "stream": False, "options": options}
    if s.json_mode:
        body["format"] = EXTRACTION_SCHEMA if s.structured_output else "json"
    think = _think_value(s.model, s.reasoning_effort)
    if think is not None:
        body["think"] = think

    url = f"{api_base()}/api/chat"
    last_err = ""
    for attempt in range(1, s.max_retries + 1):
        t0 = time.monotonic()
        try:
            status, headers, payload = _request(url, body, s.timeout_s)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            status, headers, payload = 0, {}, {"error": f"network: {e}"}
        latency = time.monotonic() - t0
        if status == 200 and isinstance(payload, dict) and "message" in payload:
            msg = payload["message"] or {}
            pt = int(payload.get("prompt_eval_count") or 0)
            ct = int(payload.get("eval_count") or 0)
            return Completion(
                content=msg.get("content") or "",
                usage={"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                       "done_reason": payload.get("done_reason")},
                model=payload.get("model", s.model),
                attempts=attempt,
                latency_s=latency,
            )
        msg_text = _error_text(payload)
        last_err = f"HTTP {status}: {msg_text}"
        # Non-retryable client errors (bad request, auth, unknown model, too large).
        if status in (400, 401, 403, 404, 413, 422):
            raise LLMError(last_err)
        if re.search(r"usage credits|subscribe|weekly|daily|usage limit", msg_text, re.I):
            # Plan quota or no credits: retrying within this run cannot succeed.
            raise LLMError(f"usage quota exhausted: {last_err}")
        wait = None
        ra = {k.lower(): v for k, v in headers.items()}.get("retry-after")
        if ra:
            try:
                wait = float(ra)
            except ValueError:
                wait = None
        if wait is None:
            wait = s.backoff_base_s * (2 ** (attempt - 1))
        wait = min(s.backoff_cap_s, wait) + random.uniform(0.5, 2.0)
        if attempt < s.max_retries:
            time.sleep(wait)
    raise LLMError(f"giving up after {s.max_retries} attempts: {last_err}")


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    """Local Ollama costs nothing per token and Ollama Cloud bills by plan, so there is no per-call price."""
    return None
