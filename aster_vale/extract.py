"""LLM evidence extraction: prompt assembly, JSON parsing, schema checks, repair retries."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .llm_client import Completion, GenerationSettings, chat
from .timeparse import DAY_KINDS, parse_call_start

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"

TOP_KEYS = (
    "roles", "meaningful_conversation", "pain_need", "invalid", "refusal", "appointment",
    "blockers", "next_step", "vague_postponement", "callback", "readiness",
)
BLOCKERS = {"family_discussion", "cost", "travel_constraint", "current_treatment", "treatment_concern"}
CALLBACK_STATUS = {"agreed", "unacknowledged", "rejected", "cancelled", "none"}
NEXT_STEPS = {"information_review", "vague_deferral", "none"}
# Only settings that change the model's answer belong in the cache key (not timeouts/retries).
GENERATION_KEYS = ("model", "temperature", "top_p", "seed", "reasoning_effort", "json_mode", "num_ctx", "structured_output")  # max tokens only bounds length


def load_prompts() -> tuple[str, str, str]:
    system = (PROMPT_DIR / "system.md").read_text(encoding="utf-8")
    user = (PROMPT_DIR / "user.md").read_text(encoding="utf-8")
    examples = (PROMPT_DIR / "examples.md").read_text(encoding="utf-8")
    return system, user, examples


def number_lines(transcript: str) -> str:
    """Preprocessing: add line ids only. Wording and speaker labels are left unchanged."""
    lines = transcript.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(f"L{i:03d} {line}" for i, line in enumerate(lines, 1) if line.strip())


def build_messages(record: dict) -> list[dict]:
    system, user_tpl, examples = load_prompts()
    ref: datetime = parse_call_start(record["call_started_at"])
    user = user_tpl.format(
        transcript_id=record["transcript_id"],
        call_started_at=record["call_started_at"],
        weekday=ref.strftime("%A"),
        timezone=record.get("timezone") or "Asia/Kolkata",
        examples=examples.strip(),
        transcript=number_lines(record["transcript"]),
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_json(text: str) -> dict:
    """Tolerant JSON parsing: strips code fences / think blocks, takes the outermost object."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip(), flags=re.S)
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object found")
        obj = json.loads(t[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON is not an object")
    return obj


def _tok(v: Any) -> str:
    return str(v or "").strip().lower().replace(" ", "_").replace("-", "_")


def check_extraction(ext: dict) -> list[str]:
    """Schema problems worth a repair retry (soft issues are normalised in combine)."""
    problems = [f"missing key '{k}'" for k in TOP_KEYS if k not in ext]
    if problems:
        return problems
    cb = ext.get("callback") or {}
    if _tok(cb.get("status")) not in CALLBACK_STATUS:
        problems.append(f"callback.status must be one of {sorted(CALLBACK_STATUS)}")
    for o in cb.get("options") or []:
        if not isinstance(o, dict) or _tok(o.get("day_kind")) not in DAY_KINDS:
            problems.append(f"callback.options day_kind invalid: {o!r}")
    when = (ext.get("appointment") or {}).get("when")
    if when is not None and (not isinstance(when, dict) or _tok(when.get("day_kind")) not in DAY_KINDS):
        problems.append(f"appointment.when day_kind invalid: {when!r}")
    blk = ext.get("blockers") or {}
    if _tok(blk.get("primary")) not in BLOCKERS | {"tie", "none"}:
        problems.append("blockers.primary invalid")
    if _tok((ext.get("next_step") or {}).get("primary")) not in NEXT_STEPS:
        problems.append("next_step.primary invalid")
    return problems


def cache_key(messages: list[dict], settings: GenerationSettings) -> str:
    """Cache key = hash of the full request (prompt + transcript + settings).

    This caches the model's own answer to an identical request, so re-runs do not
    re-spend tokens. It never stores or looks up gold labels.
    """
    gen = {k: v for k, v in settings.to_dict().items() if k in GENERATION_KEYS}
    blob = json.dumps({"m": messages, "s": gen}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def extract(record: dict, settings: GenerationSettings, cache_dir: Optional[Path] = None,
            max_repairs: int = 2, chat_fn=chat) -> tuple[dict, dict]:
    """Return (extraction, meta). meta has usage, attempts, latency, cache flag.

    chat_fn is injectable for tests; the default calls Ollama (aster_vale.llm_client).
    """
    messages = build_messages(record)
    key = cache_key(messages, settings)
    if cache_dir is not None:
        f = cache_dir / f"{key}.json"
        if f.exists():
            cached = json.loads(f.read_text(encoding="utf-8"))
            return cached["extraction"], {**cached["meta"], "cached": True}

    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    meta: dict[str, Any] = {"attempts": 0, "repairs": 0, "latency_s": 0.0, "cached": False}
    convo = list(messages)
    last_problem = ""
    for repair in range(max_repairs + 1):
        comp: Completion = chat_fn(convo, settings)
        meta["attempts"] += comp.attempts
        meta["latency_s"] += comp.latency_s
        meta["model"] = comp.model
        for k in usage_total:
            usage_total[k] += int(comp.usage.get(k, 0) or 0)
        try:
            ext = parse_json(comp.content)
            problems = check_extraction(ext)
        except (ValueError, json.JSONDecodeError) as e:
            ext, problems = None, [f"unparseable JSON: {e}"]
        if not problems:
            meta["usage"] = usage_total
            meta["repairs"] = repair
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{key}.json").write_text(
                    json.dumps({"extraction": ext, "meta": meta}, ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
            return ext, meta
        last_problem = "; ".join(problems)
        convo = messages + [
            {"role": "assistant", "content": (comp.content or "")[:6000]},
            {"role": "user", "content": f"Your JSON had problems: {last_problem}. Return the corrected complete JSON object only."},
        ]
    meta["usage"] = usage_total
    raise ValueError(f"extraction failed after repairs: {last_problem}")
