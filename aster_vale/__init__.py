"""Aster Vale Pain Clinic call-labelling workflow (policy assignment-v2).

Pipeline: transcript -> LLM evidence extraction (small questions, JSON) ->
deterministic Python rules -> {disposition, sub_disposition, lead_quality,
next_call_at}.
"""

POLICY_VERSION = "assignment-v2"
__version__ = "1.0.0"
