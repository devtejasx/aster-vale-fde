"""Per-line speaker-role correction with a word n-gram Naive Bayes classifier.

The exported speaker labels are mostly right but sometimes swapped. We train a
multinomial NB on the (noisy) labels of every line in a corpus, then combine its
log-odds with a prior that trusts the given label. A line is re-assigned only
when its wording is strongly typical of the other role (e.g. a "Customer:" line
that says "the doctor is available from 11 to 5, consultation is 650 rupees").
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LINE_RE = re.compile(r"^\s*(Agent|Customer)\s*:\s*(.*)$", re.I)
TOKEN_RE = re.compile(r"[a-z][a-z']+|\d+")


@dataclass
class Line:
    idx: int
    tag: str          # label as exported: "agent" | "customer" | "unknown"
    text: str
    role: str = ""    # corrected role
    agent_logodds: float = 0.0


def split_lines(transcript: str) -> list[Line]:
    out = []
    for i, raw in enumerate(transcript.replace("\r\n", "\n").split("\n")):
        if not raw.strip():
            continue
        m = LINE_RE.match(raw)
        if m:
            out.append(Line(i, m.group(1).lower(), m.group(2)))
        else:
            out.append(Line(i, "unknown", raw.strip()))
    return out


def features(text: str) -> list[str]:
    toks = TOKEN_RE.findall(text.lower())
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


class RoleNB:
    def __init__(self, alpha: float = 1.0, tag_prior: float = 2.5, max_feature_lo: float = 2.0):
        self.alpha = alpha
        self.tag_prior = tag_prior
        self.max_feature_lo = max_feature_lo
        self.counts = {"agent": Counter(), "customer": Counter()}
        self.totals = {"agent": 0, "customer": 0}
        self.vocab: set[str] = set()

    def fit(self, transcripts: Iterable[str]) -> "RoleNB":
        for t in transcripts:
            for ln in split_lines(t):
                if ln.tag in self.counts:
                    f = features(ln.text)
                    self.counts[ln.tag].update(f)
        self.totals = {k: sum(v.values()) for k, v in self.counts.items()}
        self.vocab = set(self.counts["agent"]) | set(self.counts["customer"])
        return self

    def log_odds(self, text: str) -> float:
        """Content-only log-odds that a line was spoken by the agent."""
        v = len(self.vocab) + 1
        lo = 0.0
        for f in features(text):
            if f not in self.vocab:
                continue
            pa = (self.counts["agent"][f] + self.alpha) / (self.totals["agent"] + self.alpha * v)
            pc = (self.counts["customer"][f] + self.alpha) / (self.totals["customer"] + self.alpha * v)
            # clip each feature so one rare word cannot flip a line on its own
            lo += max(-self.max_feature_lo, min(self.max_feature_lo, math.log(pa / pc)))
        return lo

    def assign(self, lines: list[Line]) -> list[Line]:
        for ln in lines:
            content = self.log_odds(ln.text)
            prior = self.tag_prior if ln.tag == "agent" else -self.tag_prior if ln.tag == "customer" else 0.0
            ln.agent_logodds = content + prior
            ln.role = "agent" if ln.agent_logodds > 0 else "customer"
        return lines

    def transcript_swap_margin(self, lines: list[Line]) -> float:
        """Mean content log-odds(agent) of Customer-tagged lines minus that of Agent-tagged lines.

        > 0 means the two labels look globally swapped. Aggregating over every line
        is far more reliable than flipping individual lines, because customers often
        echo the agent's vocabulary in single questions.
        """
        a = [self.log_odds(l.text) for l in lines if l.tag == "agent"]
        c = [self.log_odds(l.text) for l in lines if l.tag == "customer"]
        if not a or not c:
            return 0.0
        return sum(c) / len(c) - sum(a) / len(a)

    def assign_transcript(self, lines: list[Line], margin: float = 0.0) -> bool:
        """Swap all Agent/Customer tags if the transcript looks globally swapped. Returns True if swapped."""
        swapped = self.transcript_swap_margin(lines) > margin
        for ln in lines:
            if ln.tag in ("agent", "customer"):
                ln.role = ({"agent": "customer", "customer": "agent"}[ln.tag]) if swapped else ln.tag
            else:
                ln.role = "customer"
        return swapped

    def to_json(self) -> str:
        return json.dumps({"alpha": self.alpha, "tag_prior": self.tag_prior, "max_feature_lo": self.max_feature_lo,
                           "counts": {k: dict(v) for k, v in self.counts.items()}})

    @classmethod
    def from_json(cls, s: str) -> "RoleNB":
        d = json.loads(s)
        m = cls(d["alpha"], d["tag_prior"], d["max_feature_lo"])
        m.counts = {k: Counter(v) for k, v in d["counts"].items()}
        m.totals = {k: sum(v.values()) for k, v in m.counts.items()}
        m.vocab = set(m.counts["agent"]) | set(m.counts["customer"])
        return m


def load_or_fit(model_path: Path, corpus_jsonl: Path) -> RoleNB:
    if model_path.exists():
        return RoleNB.from_json(model_path.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in corpus_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    m = RoleNB().fit(r["transcript"] for r in rows)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(m.to_json(), encoding="utf-8")
    return m
