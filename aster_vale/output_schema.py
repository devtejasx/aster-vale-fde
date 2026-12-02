"""JSON schema of the extraction answer (mirrors the Output section of prompts/system.md).

Sent to Ollama as the `format` field: Ollama compiles it into a decoding grammar, so even a
small local model can only emit syntactically valid JSON with allowed enum values. The
prompt still carries the full instructions; this only constrains the shape.
"""
from __future__ import annotations

from .timeparse import DAY_KINDS

EVIDENCE = {"type": "string", "maxLength": 240}
BOOL = {"type": "boolean"}
INT_OR_NULL = {"type": ["integer", "null"]}

BLOCKER_KEYS = ["family_discussion", "cost", "travel_constraint", "current_treatment", "treatment_concern"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
PERIODS = ["am", "pm", "morning", "afternoon", "evening", "night", "lunch", "noon"]


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TIME_SPEC = _obj({
    "day_kind": {"type": "string", "enum": sorted(DAY_KINDS)},
    "n": INT_OR_NULL,
    "weekday": {"enum": WEEKDAYS + [None]},
    "day_of_month": INT_OR_NULL,
    "month": INT_OR_NULL,
    "year": INT_OR_NULL,
    "hour": INT_OR_NULL,
    "minute": INT_OR_NULL,
    "period": {"enum": PERIODS + [None]},
})

EXTRACTION_SCHEMA = _obj({
    "roles": _obj({"evidence": EVIDENCE, "customer_is_patient": {"type": ["boolean", "null"]}}),
    "meaningful_conversation": _obj({"evidence": EVIDENCE, "value": BOOL}),
    "pain_need": _obj({"evidence": EVIDENCE, "value": {"type": "string", "enum": ["yes", "no", "unclear"]}}),
    "invalid": _obj({
        "evidence": EVIDENCE, "wrong_contact": BOOL, "test_enquiry": BOOL, "no_pain_need": BOOL,
        "patient_under_15": BOOL, "outside_service_area": BOOL,
    }),
    "refusal": _obj({"evidence": EVIDENCE, "final_refusal": BOOL, "do_not_contact": BOOL}),
    "appointment": _obj({
        "evidence": EVIDENCE, "confirmed": BOOL, "mode": {"type": "string", "enum": ["clinic", "online"]},
        "replaces_existing_or_missed": BOOL, "when": TIME_SPEC,
    }),
    "blockers": _obj({
        "evidence": EVIDENCE,
        "final_blockers": {"type": "array", "items": {"type": "string", "enum": BLOCKER_KEYS}, "maxItems": 5},
        "primary": {"type": "string", "enum": BLOCKER_KEYS + ["tie", "none"]},
    }),
    "next_step": _obj({"evidence": EVIDENCE,
                       "primary": {"type": "string", "enum": ["information_review", "vague_deferral", "none"]}}),
    "vague_postponement": _obj({"evidence": EVIDENCE, "value": BOOL}),
    "callback": _obj({
        "evidence": EVIDENCE,
        "status": {"type": "string", "enum": ["agreed", "unacknowledged", "rejected", "cancelled", "none"]},
        "options": {"type": "array", "items": TIME_SPEC, "maxItems": 4},
    }),
    "readiness": _obj({
        "evidence": EVIDENCE, "need_or_willingness_unclear": BOOL, "exploratory_only": BOOL,
        "consult_deferred_over_30_days": BOOL,
    }),
})
