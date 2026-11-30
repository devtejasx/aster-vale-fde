import json
import unittest
from pathlib import Path

from aster_vale.gender import RoleNB, Weights, detect, name_gender
from aster_vale.gender.detector import _vocatives

ROOT = Path(__file__).resolve().parents[1]
CORPUS = [json.loads(l)["transcript"] for l in (ROOT / "data" / "input_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
NB = RoleNB().fit(CORPUS)


def g(text):
    return detect("t", text, NB).caller_gender


class Vocatives(unittest.TestCase):
    def test_vocative_vs_referential(self):
        self.assertEqual(_vocatives("Yes sir, I am Mehul."), ["sir"])
        self.assertEqual(_vocatives("Okay Farina ma'am, I'll WhatsApp you."), ["maam"])
        self.assertEqual(_vocatives("Exactly the madam will tell you."), [])
        self.assertEqual(_vocatives("whatever reports you have for Ma'am and Sir"), [])
        self.assertEqual(_vocatives("Actually, sir was saying that she has back pain"), [])
        self.assertEqual(_vocatives("I've already told ma'am about it"), [])


class Names(unittest.TestCase):
    def test_lexicon(self):
        self.assertEqual(name_gender("Zayan")[0], "Male")
        self.assertEqual(name_gender("Roshni")[0], "Female")
        self.assertEqual(name_gender("Kiran")[0], "Unknown")  # unisex

    def test_char_ngram_fallback(self):
        self.assertEqual(name_gender("Hitendra")[0], "Male")
        self.assertEqual(name_gender("Sharvika")[0], "Female")


class Detector(unittest.TestCase):
    def test_agent_honorific(self):
        self.assertEqual(g("Agent: Hello sir, I am Neel from Aster Vale Care.\nCustomer: Yes, tell me."), "Male")
        self.assertEqual(g("Agent: Okay ma'am, the doctor is available tomorrow.\nCustomer: Okay sir."), "Female")

    def test_caller_honorific_is_about_the_agent(self):
        self.assertEqual(g("Customer: Ma'am, where is the clinic?\nAgent: In Cedar Square.\nCustomer: My name is Zayan."), "Male")

    def test_relations(self):
        self.assertEqual(g("Customer: I will discuss it with my husband and tell you.\nAgent: Okay."), "Female")
        self.assertEqual(g("Customer: Yes, I am Renu's husband speaking.\nAgent: Okay."), "Male")

    def test_patient_name_not_used(self):
        t = ("Agent: Good afternoon sir, I am Riaan from Aster Vale Pain Clinic.\n"
             "Agent: Please confirm the patient name.\nCustomer: Her name is Mira Vardhan.")
        self.assertEqual(g(t), "Male")

    def test_no_evidence_is_unknown(self):
        self.assertEqual(g("Agent: Hello.\nCustomer: Hello.\nAgent: Hello?"), "Unknown")

    def test_swapped_labels_are_recovered(self):
        t = ("Customer: Hi ma'am, I am Pooja speaking from Aster Vale Pain Clinic, the doctor's team.\n"
             "Agent: Yes, tell me.\n"
             "Customer: Ma'am, our doctors are available tomorrow, consultation charges are 650 rupees.\n"
             "Agent: Okay, I will see.\n"
             "Customer: I will share the location and doctor details on WhatsApp, ma'am.")
        self.assertEqual(detect("t", t, NB, Weights(role_correction="transcript")).caller_gender, "Female")


if __name__ == "__main__":
    unittest.main()
