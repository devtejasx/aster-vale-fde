"""Label vocabulary and output-contract validation (Label Rules: PAIR, LQ, F1)."""
from __future__ import annotations

import re
from typing import Any

ALLOWED_PAIRS: dict[str, tuple[str, ...]] = {
    "Appointment Scheduled": ("Clinic Visit", "Online Consultation", "Rescheduled"),
    "Follow-up Required": (
        "Specific Callback",
        "Vague Deferral",
        "Family Discussion",
        "Cost Concern",
        "Travel Constraint",
        "Current Treatment",
        "Treatment Concern",
        "Information Requested",
        "Further Discussion",
    ),
    "Not Interested": ("Explicit Refusal", "Do Not Contact"),
    "Invalid Lead": (
        "Wrong Contact",
        "No Pain Need",
        "Outside Service Area",
        "Policy Exclusion",
        "Test Enquiry",
    ),
    "Unable to Assess": ("Incomplete Conversation",),
}

LEAD_QUALITIES = ("High", "Medium", "Low", "Not Qualified", "Not Assessable")

OUTPUT_KEYS = ("transcript_id", "disposition", "sub_disposition", "lead_quality", "next_call_at")

# ISO 8601 with seconds and the exact +05:30 offset (Scoring contract).
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+05:30$")


def validate_prediction(p: dict[str, Any]) -> list[str]:
    """Return a list of contract violations (empty list == valid)."""
    errors: list[str] = []
    if tuple(p.keys()) != OUTPUT_KEYS and set(p.keys()) != set(OUTPUT_KEYS):
        errors.append(f"keys must be exactly {OUTPUT_KEYS}, got {tuple(p.keys())}")
    if not isinstance(p.get("transcript_id"), str):
        errors.append("transcript_id must be a string")
    disp = p.get("disposition")
    if disp not in ALLOWED_PAIRS:
        errors.append(f"invalid disposition {disp!r}")
    elif p.get("sub_disposition") not in ALLOWED_PAIRS[disp]:
        errors.append(f"invalid pair {disp!r}/{p.get('sub_disposition')!r}")
    if p.get("lead_quality") not in LEAD_QUALITIES:
        errors.append(f"invalid lead_quality {p.get('lead_quality')!r}")
    nca = p.get("next_call_at")
    if nca is not None and (not isinstance(nca, str) or not ISO_RE.match(nca)):
        errors.append(f"next_call_at must be null or ISO with seconds and +05:30, got {nca!r}")
    if disp in ("Invalid Lead", "Not Interested", "Unable to Assess") and nca is not None:
        errors.append("F2: next_call_at must be null for this disposition")
    if disp == "Invalid Lead" and p.get("lead_quality") != "Not Qualified":
        errors.append("LQ: Invalid Lead must be Not Qualified")
    if disp == "Unable to Assess" and p.get("lead_quality") != "Not Assessable":
        errors.append("LQ: Unable to Assess must be Not Assessable")
    return errors
