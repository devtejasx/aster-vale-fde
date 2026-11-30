"""Caller-gender detection from call transcripts without any transformer model.

Signals (log-odds, positive = male), all computed on role-corrected lines:

1. Vocative honorifics the AGENT uses for the caller: "Yes sir", "Okay ma'am",
   "Farina ma'am". Referential uses ("the madam will tell you", "Ma'am and Sir"
   for parents, "sir was saying") are filtered by the neighbouring words.
2. Titles the agent uses: "Mr. Naren", "Miss Kavita", "Mrs. ...".
3. The caller's own name ("My name is Zayan", "I am Meera speaking", or the
   answer to the agent's "your good name?"), looked up in a first-name lexicon
   with a character n-gram Naive Bayes fallback. Agent names and patient names
   (answers to "patient's / father's name") are excluded.
4. Relational self-references: caller "my husband" -> female, "my wife" ->
   male, "I am Renu's husband speaking" -> male; agent "your husband" -> female.
5. Self-descriptions ("I am a housewife", "I'm pregnant") and, when present in
   romanised Hindi, gendered verb endings (karungi / karunga).

Score = weighted sum; P(male) = sigmoid(score); |score| < threshold -> Unknown.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

from .names import name_gender
from .roles import Line, RoleNB, split_lines

HONORIFIC_RE = re.compile(r"\b(sir|ma'?am|madam|mam)\b", re.I)
WORD_RE = re.compile(r"[A-Za-z']+")
REFERENTIAL_PREV = {"the", "a", "an", "that", "this", "your", "our", "his", "her", "their", "told", "tell",
                    "to", "for", "with", "and", "or", "both", "about", "ask", "asked", "inform"}
REFERENTIAL_NEXT = {"has", "have", "had", "is", "was", "were", "will", "would", "can", "could", "should",
                    "said", "says", "told", "and", "or", "who", "sits", "comes", "came", "doctor"}

TITLE_RE = re.compile(r"\b(Mr|Mrs|Miss|Ms|Shrimati|Smt|Shri)\.?\s+([A-Z][a-z]+)")
TITLE_GENDER = {"mr": 1, "shri": 1, "mrs": -1, "miss": -1, "ms": -1, "shrimati": -1, "smt": -1}

SELF_NAME_RES = [
    re.compile(r"\bmy (?:good )?name is ([A-Z][a-z]+)", re.I),
    re.compile(r"\b(?:I am|I'm|this is) ([A-Z][a-z]+) (?:speaking|here|from home)\b"),
    re.compile(r"^\s*(?:Hello,?\s*)?(?:sir|ma'?am)?,?\s*(?:I am|I'm|this is) ([A-Z][a-z]+)[.,!]?\s*$"),
]
ASK_NAME_RE = re.compile(r"\b(?:your (?:good |full )?name|who am i speaking (?:to|with)|may i know your name)\b", re.I)
ASK_OTHER_NAME_RE = re.compile(r"\b(?:patient|father|mother|son|daughter|wife|husband|her|his|him|their|mom|dad)'?s?\b"
                               r".{0,12}\bname\b|\bname of (?:the )?patient\b", re.I)
AGENT_SELF_NAME_RES = [
    re.compile(r"\b(?:I am|I'm|this is|my name is)\s+([A-Z][a-z]+)\b"),
    re.compile(r"\b([A-Z][a-z]+) speaking from\b"),
]
ADDRESS_JI_RE = re.compile(r"\b([A-Z][a-z]+) (?:ji|sir|ma'?am|madam)\b")
SPEAKING_TO_RE = re.compile(r"\b(?:speaking (?:to|with)|talking to)\s+(?:Mr\.?\s+|Mrs\.?\s+|Miss\s+)?([A-Z][a-z]+)")
NAME_STOP = {"Yes", "No", "Okay", "Ok", "Sir", "Ma", "Madam", "Hello", "Hi", "My", "It", "Its", "The", "This",
             "That", "Sorry", "Thank", "Thanks", "Please", "Aster", "Vale", "Doctor", "Dr", "Good", "Wait",
             "Just", "So", "And", "But", "What", "Tell", "Mr", "Mrs", "Miss", "Ms", "Hmm", "Haan", "Right",
             "Sure", "Fine", "Actually", "Well", "Look", "See", "Speaking", "One", "Two", "Brother"}

REL_SELF = [  # (regex on caller lines, log-odds, label)
    (re.compile(r"\bmy husband\b", re.I), -2.0, "caller says 'my husband'"),
    (re.compile(r"\bmy wife\b", re.I), 2.0, "caller says 'my wife'"),
    (re.compile(r"\b(?:I am|I'm|this is)\s+(?:[A-Z][a-z]+'s|his|her)\s+husband\b", re.I), 3.0, "caller: 'I am X's husband'"),
    (re.compile(r"\b(?:I am|I'm|this is)\s+(?:[A-Z][a-z]+'s|his|her)\s+wife\b", re.I), -3.0, "caller: 'I am X's wife'"),
    (re.compile(r"\b(?:I am|I'm) (?:a )?(?:housewife|homemaker|pregnant|a woman|a lady|a mother)\b", re.I), -2.0, "female self-description"),
    (re.compile(r"\b(?:my periods|my pregnancy|my delivery|my menopause)\b", re.I), -2.0, "female self-description"),
    (re.compile(r"\b(?:I am|I'm) (?:a man|a gentleman)\b", re.I), 2.0, "male self-description"),
    (re.compile(r"\b\w+(?:ungi|oongi)\b|\b(?:rahi|sakti) (?:hoon|hu|hun)\b", re.I), -1.0, "feminine Hindi verb form"),
    (re.compile(r"\b\w+(?:unga|oonga)\b|\b(?:raha|sakta) (?:hoon|hu|hun)\b", re.I), 1.0, "masculine Hindi verb form"),
]
REL_AGENT = [  # agent talking about the caller's relations
    (re.compile(r"\byour husband\b", re.I), -1.5, "agent says 'your husband'"),
    (re.compile(r"\byour wife\b", re.I), 1.5, "agent says 'your wife'"),
]


@dataclass
class Evidence:
    cue: str
    weight: float
    line: int
    text: str


@dataclass
class GenderResult:
    transcript_id: str
    caller_gender: str
    p_male: float
    score: float
    evidence: list[Evidence] = field(default_factory=list)
    multiple_speakers_suspected: bool = False
    roles_flipped: int = 0

    def to_dict(self, max_evidence: int = 8) -> dict:
        ev = sorted(self.evidence, key=lambda e: -abs(e.weight))[:max_evidence]
        conf = self.p_male if self.caller_gender == "Male" else 1 - self.p_male if self.caller_gender == "Female" else \
            max(self.p_male, 1 - self.p_male)
        return {
            "transcript_id": self.transcript_id,
            "caller_gender": self.caller_gender,
            "confidence": round(conf, 3),
            "score": round(self.score, 3),
            "multiple_speakers_suspected": self.multiple_speakers_suspected,
            "roles_flipped": self.roles_flipped,
            "evidence": [{"cue": e.cue, "weight": round(e.weight, 2), "line": e.line, "text": e.text[:120]} for e in ev],
        }


def _vocatives(text: str) -> list[str]:
    """Return honorific tokens used vocatively (addressing the listener)."""
    out = []
    for m in HONORIFIC_RE.finditer(text):
        before = WORD_RE.findall(text[: m.start()])
        after = text[m.end():]
        prev = before[-1].lower() if before else ""
        nxt_words = WORD_RE.findall(after)
        nxt = nxt_words[0].lower() if nxt_words else ""
        if after.startswith("'s"):
            continue
        if prev in REFERENTIAL_PREV or nxt in REFERENTIAL_NEXT:
            continue
        tok = m.group(1).lower()
        out.append("sir" if tok == "sir" else "maam")
    return out


@dataclass
class Weights:
    honorific_scale: float = 4.0     # cap of the honorific evidence (tanh-saturated)
    honorific_softness: float = 3.0  # vocatives needed to approach the cap
    title: float = 2.5
    self_name: float = 0.8           # multiplier on name log-odds (lexicon = +/-3)
    asked_name: float = 0.8
    addressed_name: float = 0.5
    speaking_to_name: float = 0.3
    threshold: float = 1.0
    use_honorifics: bool = True
    use_titles: bool = True
    use_names: bool = True
    use_relations: bool = True
    # "transcript": swap all tags only if the whole call looks swapped (default);
    # "line": per-line NB re-assignment (kept for the ablation; it over-flips); "off": trust tags.
    role_correction: str = "transcript"


def detect(transcript_id: str, transcript: str, role_model: Optional[RoleNB], w: Weights = Weights()) -> GenderResult:
    lines = split_lines(transcript)
    flipped = 0
    if role_model is not None and w.role_correction == "line":
        role_model.assign(lines)
        flipped = sum(1 for ln in lines if ln.tag in ("agent", "customer") and ln.role != ln.tag)
    elif role_model is not None and w.role_correction == "transcript":
        if role_model.assign_transcript(lines):
            flipped = sum(1 for ln in lines if ln.tag in ("agent", "customer"))
    else:
        for ln in lines:
            ln.role = ln.tag if ln.tag in ("agent", "customer") else "customer"

    ev: list[Evidence] = []
    agent_lines = [ln for ln in lines if ln.role == "agent"]
    caller_lines = [ln for ln in lines if ln.role == "customer"]

    # 1. Vocative honorifics from the agent.
    if w.use_honorifics:
        s = m = 0
        first: dict[str, Line] = {}
        for ln in agent_lines:
            for v in _vocatives(ln.text):
                s += v == "sir"
                m += v == "maam"
                first.setdefault(v, ln)
        if s or m:
            val = w.honorific_scale * math.tanh((s - m) / w.honorific_softness)
            ref = first.get("sir" if s >= m else "maam")
            ev.append(Evidence(f"agent vocatives sir={s} ma'am={m}", val, ref.idx, ref.text))

    # 2. Titles in agent lines (counted once per gender).
    if w.use_titles:
        seen = set()
        for ln in agent_lines:
            for t, nm in TITLE_RE.findall(ln.text):
                g = TITLE_GENDER[t.lower()]
                if g not in seen:
                    seen.add(g)
                    ev.append(Evidence(f"agent title '{t}. {nm}'", g * w.title, ln.idx, ln.text))

    # 3. Names.
    if w.use_names:
        agent_names = set()
        for ln in agent_lines:
            for rx in AGENT_SELF_NAME_RES:
                agent_names.update(rx.findall(ln.text))
        used = set()

        def add_name(nm: str, mult: float, why: str, ln: Line):
            if not nm or nm in NAME_STOP or nm in agent_names or nm.lower() in used:
                return
            g, lo, src = name_gender(nm)
            if g == "Unknown":
                return
            used.add(nm.lower())
            ev.append(Evidence(f"{why} '{nm}' -> {g} ({src})", lo * mult, ln.idx, ln.text))

        for ln in caller_lines:
            for rx in SELF_NAME_RES:
                for nm in rx.findall(ln.text):
                    add_name(nm, w.self_name, "caller's own name", ln)
        # answer to the agent's "what is your (good) name?"
        for i, ln in enumerate(lines):
            if ln.role == "agent" and ASK_NAME_RE.search(ln.text) and not ASK_OTHER_NAME_RE.search(ln.text):
                nxt = next((x for x in lines[i + 1 : i + 3] if x.role == "customer"), None)
                if nxt:
                    cand = [c for c in re.findall(r"\b([A-Z][a-z]+)\b", nxt.text) if c not in NAME_STOP]
                    if cand:
                        add_name(cand[0], w.asked_name, "answer to 'your name?'", nxt)
        for ln in agent_lines:
            for nm in ADDRESS_JI_RE.findall(ln.text):
                add_name(nm, w.addressed_name, "agent addresses caller as", ln)
            for nm in SPEAKING_TO_RE.findall(ln.text):
                add_name(nm, w.speaking_to_name, "agent asks to speak to", ln)

    # 4/5. Relations and self-descriptions.
    if w.use_relations:
        for rx, wt, label in REL_SELF:
            hit = next((ln for ln in caller_lines if rx.search(ln.text)), None)
            if hit:
                ev.append(Evidence(label, wt, hit.idx, hit.text))
        for rx, wt, label in REL_AGENT:
            hit = next((ln for ln in agent_lines if rx.search(ln.text)), None)
            if hit:
                ev.append(Evidence(label, wt, hit.idx, hit.text))

    score = sum(e.weight for e in ev)
    p = 1 / (1 + math.exp(-score))
    label = "Male" if score >= w.threshold else "Female" if score <= -w.threshold else "Unknown"
    pos = sum(e.weight for e in ev if e.weight > 0)
    neg = sum(e.weight for e in ev if e.weight < 0)
    return GenderResult(transcript_id, label, p, score, ev, multiple_speakers_suspected=pos >= 2 and neg <= -2,
                        roles_flipped=flipped)
