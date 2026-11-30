import unittest

from aster_vale.combine import combine
from aster_vale.schema import validate_prediction

CALL = "2026-11-09T14:00:00+05:30"  # Monday


def ext(**over):
    base = {
        "roles": {"customer_is_patient": True},
        "meaningful_conversation": {"value": True},
        "pain_need": {"value": "yes"},
        "invalid": {k: False for k in ("wrong_contact", "test_enquiry", "no_pain_need", "patient_under_15", "outside_service_area")},
        "refusal": {"final_refusal": False, "do_not_contact": False},
        "appointment": {"confirmed": False, "mode": "clinic", "replaces_existing_or_missed": False, "when": {"day_kind": "none"}},
        "blockers": {"final_blockers": [], "primary": "none"},
        "next_step": {"primary": "none"},
        "vague_postponement": {"value": False},
        "callback": {"status": "none", "options": []},
        "readiness": {"need_or_willingness_unclear": False, "exploratory_only": False, "consult_deferred_over_30_days": False},
    }
    for k, v in over.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) else v
    return base


def run(e):
    labels, _ = combine(e, CALL)
    assert not validate_prediction({"transcript_id": "x", **labels}), labels
    return labels


class PolicyExamples(unittest.TestCase):
    def test_ex1_specific_callback(self):
        l = run(ext(callback={"status": "agreed", "options": [{"day_kind": "tomorrow", "hour": 4}]}))
        self.assertEqual((l["sub_disposition"], l["next_call_at"]), ("Specific Callback", "2026-11-10T16:00:00+05:30"))

    def test_ex2_vague_deferral(self):
        l = run(ext(vague_postponement={"value": True}, next_step={"primary": "vague_deferral"}))
        self.assertEqual((l["sub_disposition"], l["next_call_at"]), ("Vague Deferral", "2026-11-12T11:00:00+05:30"))

    def test_ex3_appointment_is_not_callback(self):
        l = run(ext(appointment={"confirmed": True, "when": {"day_kind": "tomorrow", "hour": 15}}))
        self.assertEqual(l, {"disposition": "Appointment Scheduled", "sub_disposition": "Clinic Visit",
                             "lead_quality": "High", "next_call_at": None})

    def test_ex4_unspecified_agent_call(self):
        l = run(ext())
        self.assertEqual((l["sub_disposition"], l["next_call_at"]), ("Further Discussion", "2026-11-10T11:00:00+05:30"))

    def test_ex5_final_no_contact(self):
        l = run(ext(refusal={"do_not_contact": True}, callback={"status": "cancelled", "options": [{"day_kind": "tomorrow"}]}))
        self.assertEqual(l, {"disposition": "Not Interested", "sub_disposition": "Do Not Contact",
                             "lead_quality": "Low", "next_call_at": None})

    def test_ex6_commitment_vs_blocker(self):
        fam = run(ext(blockers={"final_blockers": ["family_discussion"], "primary": "family_discussion"}))
        self.assertEqual((fam["sub_disposition"], fam["lead_quality"]), ("Family Discussion", "Medium"))
        d6 = run(ext(appointment={"confirmed": True, "when": {"day_kind": "in_n_days", "n": 6}}))
        d7 = run(ext(appointment={"confirmed": True, "when": {"day_kind": "in_n_days", "n": 7}}))
        self.assertEqual((d6["lead_quality"], d7["lead_quality"]), ("High", "Medium"))


class Precedence(unittest.TestCase):
    def test_invalid_beats_everything(self):
        l = run(ext(invalid={"wrong_contact": True}, refusal={"final_refusal": True}, appointment={"confirmed": True}))
        self.assertEqual((l["disposition"], l["sub_disposition"], l["lead_quality"], l["next_call_at"]),
                         ("Invalid Lead", "Wrong Contact", "Not Qualified", None))

    def test_invalid_tiebreak(self):
        l = run(ext(invalid={"no_pain_need": True, "test_enquiry": True}))
        self.assertEqual(l["sub_disposition"], "Test Enquiry")

    def test_refusal_beats_appointment(self):
        l = run(ext(refusal={"final_refusal": True}, appointment={"confirmed": True}))
        self.assertEqual(l["disposition"], "Not Interested")

    def test_rescheduled_beats_online(self):
        l = run(ext(appointment={"confirmed": True, "mode": "online", "replaces_existing_or_missed": True,
                                 "when": {"day_kind": "tomorrow", "hour": 3}}))
        self.assertEqual(l["sub_disposition"], "Rescheduled")

    def test_unable_to_assess(self):
        l = run(ext(meaningful_conversation={"value": False}, callback={"status": "agreed", "options": [{"day_kind": "tomorrow"}]}))
        self.assertEqual(l, {"disposition": "Unable to Assess", "sub_disposition": "Incomplete Conversation",
                             "lead_quality": "Not Assessable", "next_call_at": None})

    def test_blocker_owns_sub_but_callback_time_kept(self):
        l = run(ext(blockers={"final_blockers": ["travel_constraint"], "primary": "travel_constraint"},
                    callback={"status": "agreed", "options": [{"day_kind": "date", "day_of_month": 26}]}))
        self.assertEqual((l["sub_disposition"], l["next_call_at"]), ("Travel Constraint", "2026-11-26T11:00:00+05:30"))

    def test_blocker_tie_order(self):
        l = run(ext(blockers={"final_blockers": ["treatment_concern", "cost"], "primary": "tie"}))
        self.assertEqual(l["sub_disposition"], "Cost Concern")

    def test_vague_fallback_regardless_of_blocker(self):
        l = run(ext(blockers={"final_blockers": ["cost"], "primary": "cost"}, vague_postponement={"value": True}))
        self.assertEqual(l["next_call_at"], "2026-11-12T11:00:00+05:30")

    def test_unacknowledged_callback_ignored(self):
        l = run(ext(callback={"status": "unacknowledged", "options": [{"day_kind": "weekday", "weekday": "wednesday"}]}))
        self.assertEqual(l["next_call_at"], "2026-11-10T11:00:00+05:30")

    def test_past_callback_falls_back(self):
        l = run(ext(callback={"status": "agreed", "options": [{"day_kind": "today", "hour": 10, "period": "am"}]},
                    vague_postponement={"value": False}))
        self.assertEqual(l["next_call_at"], "2026-11-10T11:00:00+05:30")

    def test_distinct_callback_with_appointment(self):
        l = run(ext(appointment={"confirmed": True, "when": {"day_kind": "weekday", "weekday": "friday", "hour": 2}},
                    callback={"status": "agreed", "options": [{"day_kind": "tomorrow"}]}))
        self.assertEqual((l["disposition"], l["next_call_at"]), ("Appointment Scheduled", "2026-11-10T11:00:00+05:30"))

    def test_low_and_not_assessable(self):
        self.assertEqual(run(ext(readiness={"exploratory_only": True}))["lead_quality"], "Low")
        self.assertEqual(run(ext(readiness={"consult_deferred_over_30_days": True}))["lead_quality"], "Low")
        self.assertEqual(run(ext(readiness={"need_or_willingness_unclear": True}))["lead_quality"], "Not Assessable")

    def test_lenient_llm_values(self):
        l = run(ext(appointment={"confirmed": "true", "mode": "Online", "when": {"day_kind": "tomorrow", "hour": "4"}}))
        self.assertEqual(l["sub_disposition"], "Online Consultation")


if __name__ == "__main__":
    unittest.main()
