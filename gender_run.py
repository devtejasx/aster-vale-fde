#!/usr/bin/env python3
"""Task 2: predict the caller's gender for each transcript (no transformer models).

    python gender_run.py --input data/input_50.jsonl --output reports/gender_predictions.jsonl
    python gender_run.py --input data/input_50.jsonl --output out.jsonl --reference data/gender_reference.jsonl --ablation

The line-role Naive Bayes is fitted on the speaker tags of the bundled 50 calls
plus the input batch (it uses only the exported Agent/Customer tags, no gender labels).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from aster_vale.gender import RoleNB, Weights, detect

ROOT = Path(__file__).resolve().parent


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def evaluate(preds: dict, ref: dict) -> dict:
    ids = sorted(ref)
    correct = sum(preds[i]["caller_gender"] == ref[i] for i in ids)
    decided = [i for i in ids if preds[i]["caller_gender"] != "Unknown"]
    cm = Counter((ref[i], preds[i]["caller_gender"]) for i in ids)
    per_class = {}
    for g in ("Male", "Female"):
        tp = cm[(g, g)]
        fp = sum(v for (r, p), v in cm.items() if p == g and r != g)
        fn = sum(v for (r, p), v in cm.items() if r == g and p != g)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class[g] = {"precision": round(prec, 3), "recall": round(rec, 3),
                        "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0}
    return {
        "n": len(ids),
        "accuracy": round(correct / len(ids), 4),
        "coverage": round(len(decided) / len(ids), 4),
        "accuracy_when_decided": round(sum(preds[i]["caller_gender"] == ref[i] for i in decided) / len(decided), 4) if decided else None,
        "macro_f1": round(sum(v["f1"] for v in per_class.values()) / 2, 4),
        "per_class": per_class,
        "confusion(ref->pred)": {f"{r}->{p}": v for (r, p), v in sorted(cm.items())},
        "errors": [i for i in ids if preds[i]["caller_gender"] != ref[i]],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--reference", default=None, help="optional JSONL with transcript_id, caller_gender")
    ap.add_argument("--ablation", action="store_true", help="also score each signal family on its own")
    ap.add_argument("--report", default=None, help="optional JSON path for the evaluation report")
    args = ap.parse_args(argv)

    rows = read_jsonl(args.input)
    corpus = [r["transcript"] for r in read_jsonl(ROOT / "data" / "input_50.jsonl")]
    role_model = RoleNB().fit(corpus + [r["transcript"] for r in rows])

    def run(w: Weights) -> dict:
        return {r["transcript_id"]: detect(r["transcript_id"], r["transcript"], role_model, w).to_dict() for r in rows}

    preds = run(Weights())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(preds[r["transcript_id"]], ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} predictions to {args.output}: {dict(Counter(p['caller_gender'] for p in preds.values()))}",
          file=sys.stderr)

    if args.reference:
        ref = {r["transcript_id"]: r["caller_gender"] for r in read_jsonl(args.reference)}
        ref = {k: v for k, v in ref.items() if k in preds}
        report = {"full_system": evaluate(preds, ref)}
        if args.ablation:
            base = Weights()
            only = dict(use_honorifics=False, use_titles=False, use_names=False, use_relations=False)
            variants = {
                "honorifics_only": replace(base, **{**only, "use_honorifics": True}),
                "titles_only": replace(base, **{**only, "use_titles": True}),
                "names_only": replace(base, **{**only, "use_names": True}),
                "relations_only": replace(base, **{**only, "use_relations": True}),
                "without_honorifics": replace(base, use_honorifics=False),
                "role_correction_off": replace(base, role_correction="off"),
                "role_correction_per_line": replace(base, role_correction="line"),
            }
            for k, w in variants.items():
                ev = evaluate(run(w), ref)
                report[k] = {x: ev[x] for x in ("accuracy", "coverage", "accuracy_when_decided", "macro_f1", "errors")}
            # Stress test: every Agent/Customer tag swapped. Transcript-level role correction should undo it.
            swap = {"Agent:": "Customer:", "Customer:": "Agent:"}
            swapped_rows = [{**r, "transcript": "\n".join(
                (swap[l.split(" ", 1)[0]] + l[len(l.split(" ", 1)[0]):]) if l.split(" ", 1)[0] in swap else l
                for l in r["transcript"].split("\n"))} for r in rows]
            for name, mode in (("stress_all_tags_swapped", "transcript"), ("stress_all_tags_swapped_no_correction", "off")):
                sp = {r["transcript_id"]: detect(r["transcript_id"], r["transcript"], role_model,
                                                 replace(Weights(), role_correction=mode)).to_dict() for r in swapped_rows}
                ev = evaluate(sp, ref)
                report[name] = {x: ev[x] for x in ("accuracy", "coverage", "accuracy_when_decided", "macro_f1", "errors")}
        print(json.dumps(report, indent=1))
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
