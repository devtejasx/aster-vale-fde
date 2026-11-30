#!/usr/bin/env python3
"""Score predictions against gold labels using the assignment's scoring contract.

    python evaluate.py --pred predictions.jsonl --gold data/labeled_50.jsonl [--split data/split.json]

sub_disposition earns credit only together with the correct parent disposition.
Missing/duplicate/unparseable records score 0 on every field.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

FIELDS = ("disposition", "sub_disposition", "lead_quality", "next_call_at")
WEIGHTS = {"disposition": 15, "sub_disposition": 20, "lead_quality": 15, "next_call_at": 20}


def load(path):
    rows, dup = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = r.get("transcript_id")
            if tid in rows:
                dup.append(tid)
            rows[tid] = r
    for d in dup:
        rows.pop(d, None)
    return rows, dup


def score(preds: dict, gold: dict, ids: list[str]) -> dict:
    hits = Counter()
    exact = 0
    for tid in ids:
        g, p = gold[tid], preds.get(tid)
        if p is None:
            continue  # missing / duplicate / unparseable record: 0 on every field
        # Invalid individual values simply fail to match gold and earn 0 for that field.
        ok = {
            "disposition": p.get("disposition") == g["disposition"],
            "sub_disposition": p.get("disposition") == g["disposition"] and p.get("sub_disposition") == g["sub_disposition"],
            "lead_quality": p.get("lead_quality") == g["lead_quality"],
            "next_call_at": p.get("next_call_at") == g["next_call_at"],
        }
        for k, v in ok.items():
            hits[k] += v
        exact += all(ok.values())
    n = len(ids) or 1
    acc = {k: hits[k] / n for k in FIELDS}
    return {
        "n": len(ids),
        "accuracy": {k: round(v, 4) for k, v in acc.items()},
        "exact_match": round(exact / n, 4),
        "label_points_of_70": round(sum(acc[k] * WEIGHTS[k] for k in FIELDS), 2),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", default="data/labeled_50.jsonl")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--errors", action="store_true", help="print every mismatching field")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    preds, dup = load(args.pred)
    gold, _ = load(args.gold)
    ids = sorted(gold)
    report = {"duplicates": dup, "missing": [i for i in ids if i not in preds],
              "extra": sorted(set(preds) - set(gold)), "all": score(preds, gold, ids)}
    if args.split and Path(args.split).exists():
        sp = json.loads(Path(args.split).read_text(encoding="utf-8"))
        report["dev"] = score(preds, gold, sp["dev"])
        report["holdout"] = score(preds, gold, sp["holdout"])

    errors = []
    for tid in ids:
        p, g = preds.get(tid, {}), gold[tid]
        for k in FIELDS:
            if p.get(k) != g[k]:
                errors.append({"transcript_id": tid, "field": k, "pred": p.get(k), "gold": g[k]})
    report["error_count_by_field"] = dict(Counter(e["field"] for e in errors))
    print(json.dumps(report, indent=1))
    if args.errors:
        for e in errors:
            print(f"{e['transcript_id']:8} {e['field']:16} pred={e['pred']!s:35} gold={e['gold']}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({**report, "errors": errors}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
