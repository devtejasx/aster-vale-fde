"""Deterministic combination of LLM evidence answers into the four labels.

Every policy decision that can be written as a rule lives here (not in the
prompt), so precedence, label compatibility and time arithmetic are testable.
Rule ids refer to the "Label Rules" sheet (policy assignment-v2).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from .schema import ALLOWED_PAIRS
from .timeparse import day_offset, fallback, fmt, parse_call_start, resolve_earliest

BLOCKER_LABEL = {
    "family_discussion": "Family Discussion",
    "cost": "Cost Concern",
    "travel_constraint": "Travel Constraint",
    "current_treatment": "Current Treatment",
    "treatment_concern": "Treatment Concern",
}
# SUB tie-breaking order for equally primary blockers.
BLOCKER_ORDER = ["family_discussion", "cost", "travel_constraint", "current_treatment", "treatment_concern"]
# SUB tie-breaking order for multiple invalid reasons.
INVALID_ORDER = [
    ("test_enquiry", "Test Enquiry"),
    ("wrong_contact", "Wrong Contact"),
    ("no_pain_need", "No Pain Need"),
    ("patient_under_15", "Policy Exclusion"),
    ("outside_service_area", "Outside Service Area"),
]


def _b(v: Any) -> bool:
    """Lenient boolean coercion for LLM output."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "y", "1")
    if isinstance(v, (int, float)):
        return bool(v)
    return False


def _get(d: Any, *path: str, default: Any = None) -> Any:
    for p in path:
        if not isinstance(d, dict):
            return default
        d = d.get(p)
    return default if d is None else d


def _norm_token(v: Any) -> str:
    return str(v or "").strip().lower().replace(" ", "_").replace("-", "_")


def callback_time(ext: dict, ref: datetime) -> Optional[datetime]:
    """F3/F6/F9/F10: final acknowledged, still-active callback resolved to a future time."""
    cb = _get(ext, "callback", default={})
    if _norm_token(cb.get("status")) != "agreed":
        return None
    return resolve_earliest(cb.get("options") or [], ref)


def combine(ext: dict, call_started_at: str) -> tuple[dict, dict]:
    """Return (labels, trace). labels has disposition/sub_disposition/lead_quality/next_call_at."""
    ref = parse_call_start(call_started_at)
    trace: dict[str, Any] = {}

    meaningful = _b(_get(ext, "meaningful_conversation", "value", default=True))
    inv = _get(ext, "invalid", default={})
    ref_ = _get(ext, "refusal", default={})
    appt = _get(ext, "appointment", default={})
    readiness = _get(ext, "readiness", default={})

    # ---- Disposition (D1-D6 precedence: Invalid > Not Interested > Appointment > Follow-up > Unable)
    invalid_sub = next((label for key, label in INVALID_ORDER if _b(inv.get(key))), None)
    cb_dt = callback_time(ext, ref)
    trace["callback_resolved"] = fmt(cb_dt)

    if invalid_sub:
        disp, sub = "Invalid Lead", invalid_sub
    elif _b(ref_.get("do_not_contact")):
        disp, sub = "Not Interested", "Do Not Contact"
    elif _b(ref_.get("final_refusal")):
        disp, sub = "Not Interested", "Explicit Refusal"
    elif _b(appt.get("confirmed")):
        disp = "Appointment Scheduled"
        if _b(appt.get("replaces_existing_or_missed")):
            sub = "Rescheduled"  # precedence over modality (D3)
        elif _norm_token(appt.get("mode")) == "online":
            sub = "Online Consultation"
        else:
            sub = "Clinic Visit"
    elif not meaningful:
        disp, sub = "Unable to Assess", "Incomplete Conversation"
    else:
        disp = "Follow-up Required"
        sub = _followup_sub(ext, cb_dt, trace)

    # ---- Lead quality (LQ order: Not Qualified, Not Assessable, Low, High, Medium)
    lq = _lead_quality(ext, disp, ref, cb_dt, trace)

    # ---- next_call_at (F2, F3, F7, F8, F9)
    if disp in ("Invalid Lead", "Not Interested", "Unable to Assess"):
        nca = None
    elif cb_dt is not None:
        nca = cb_dt
    elif disp == "Appointment Scheduled":
        nca = None  # appointment reminders are not inferred
    elif _b(_get(ext, "vague_postponement", "value")):
        nca = fallback(ref, 3)
    else:
        nca = fallback(ref, 1)

    assert sub in ALLOWED_PAIRS[disp], (disp, sub)
    labels = {
        "disposition": disp,
        "sub_disposition": sub,
        "lead_quality": lq,
        "next_call_at": fmt(nca),
    }
    return labels, trace


def _followup_sub(ext: dict, cb_dt: Optional[datetime], trace: dict) -> str:
    blk = _get(ext, "blockers", default={})
    final = [_norm_token(x) for x in (blk.get("final_blockers") or []) if _norm_token(x) in BLOCKER_LABEL]
    primary = _norm_token(blk.get("primary"))
    trace["blockers"] = {"primary": primary, "final": final}
    if primary in BLOCKER_LABEL:
        return BLOCKER_LABEL[primary]
    if final:
        # "tie" or missing primary -> published tie-break order
        for key in BLOCKER_ORDER:
            if key in final:
                return BLOCKER_LABEL[key]
    # No named blocker dominates: Specific Callback, Information Requested, Vague Deferral, Further Discussion.
    if cb_dt is not None:
        return "Specific Callback"
    step = _norm_token(_get(ext, "next_step", "primary"))
    if step == "information_review":
        return "Information Requested"
    if step == "vague_deferral" or _b(_get(ext, "vague_postponement", "value")):
        return "Vague Deferral"
    return "Further Discussion"


def _lead_quality(ext: dict, disp: str, ref: datetime, cb_dt: Optional[datetime], trace: dict) -> str:
    readiness = _get(ext, "readiness", default={})
    if disp == "Invalid Lead":
        return "Not Qualified"
    if disp == "Unable to Assess" or _b(readiness.get("need_or_willingness_unclear")):
        return "Not Assessable"
    if disp == "Not Interested":
        return "Low"
    if disp == "Appointment Scheduled":
        off = day_offset(_get(ext, "appointment", "when"), ref)
        trace["appointment_offset"] = off
        # Unresolvable confirmed date: a mutually confirmed slot is almost always near-term.
        if off is None or 0 <= off <= 6:
            return "High"
        return "Medium"
    # Follow-up Required
    if _b(readiness.get("exploratory_only")) or _b(readiness.get("consult_deferred_over_30_days")):
        return "Low"
    if cb_dt is not None and (cb_dt.date() - ref.date()).days > 30:
        return "Low"  # deferral beyond 30 days without a confirmed appointment
    return "Medium"
