#!/usr/bin/env python3
"""Build the result tables for docs/ERROR_ANALYSIS.md from prediction + trace files.

    python scripts/compare_runs.py \
        --run "qwen2.5:3b=predictions/predictions_50_qwen2.5-3b.jsonl,reports/trace_50_qwen2.5-3b.jsonl" \
        --run "qwen2.5:7b=predictions/predictions_50.jsonl,reports/trace_50.jsonl" \
        --out reports/comparison.md

Every number in the error analysis comes from this script and evaluate.py, so it can be regenerated.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import FIELDS, load, score  # noqa: E402

SHORT = {"Follow-up Required": "Follow-up", "Appointment Scheduled": "Appointment", "Not Interested": "Not Int.",
         "Invalid Lead": "Invalid", "Unable to Assess": "Unable"}


def read_trace(path: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = rows[-1].get("summary", {}) if rows and "summary" in rows[-1] else {}
    return [r for r in rows if "transcript_id" in r], summary


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=predictions.jsonl,trace.jsonl")
    ap.add_argument("--gold", default=str(ROOT / "data/labeled_50.jsonl"))
    ap.add_argument("--split", default=str(ROOT / "data/split.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    gold, _ = load(args.gold)
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    ids = sorted(gold)
    out: list[str] = []
    summaries = {}

    for spec in args.run:
        name, _, paths = spec.partition("=")
        pred_path, _, trace_path = paths.partition(",")
        preds, _ = load(pred_path)
        trace, summary = read_trace(Path(trace_path))
        res = {part: score(preds, gold, part_ids) for part, part_ids in
               (("all", ids), ("dev", split["dev"]), ("holdout", split["holdout"]))}
        walls = [t.get("wall_s", 0) for t in trace if not t.get("meta", {}).get("cached")]
        usage = [t.get("meta", {}).get("usage", {}) for t in trace]
        summaries[name] = {
            "scores": res,
            "failed_records": sum(1 for t in trace if "error" in t),
            "repair_turns": sum(int(t.get("meta", {}).get("repairs", 0) or 0) for t in trace),
            "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
            "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
            "uncached_calls": len(walls),
            "median_call_s": round(statistics.median(walls), 1) if walls else None,
            "sum_call_s": round(sum(walls), 1),
            "settings": summary.get("settings", {}),
        }
        conf = Counter((gold[i]["disposition"], preds.get(i, {}).get("disposition")) for i in ids)
        summaries[name]["confusion"] = {f"{g} -> {p}": n for (g, p), n in sorted(conf.items()) if g != p}
        errs = Counter(k for i in ids for k in FIELDS if preds.get(i, {}).get(k) != gold[i][k])
        summaries[name]["errors_by_field"] = dict(errs)

    names = list(summaries)
    out.append("| Metric | " + " | ".join(f"`{n}`" for n in names) + " |")
    out.append("|---|" + "---|" * len(names))
    for part in ("all", "dev", "holdout"):
        n = summaries[names[0]]["scores"][part]["n"]
        for f in FIELDS:
            out.append(f"| {part} ({n}) {f} | " + " | ".join(pct(summaries[x]["scores"][part]["accuracy"][f]) for x in names) + " |")
        out.append(f"| {part} ({n}) **exact match** | " + " | ".join(f"**{pct(summaries[x]['scores'][part]['exact_match'])}**" for x in names) + " |")
        out.append(f"| {part} ({n}) label points /70 | " + " | ".join(str(summaries[x]["scores"][part]["label_points_of_70"]) for x in names) + " |")
    for key, label in (("failed_records", "records that fell back to the safe default"),
                       ("repair_turns", "JSON repair turns"),
                       ("median_call_s", "median seconds per call (uncached)"),
                       ("sum_call_s", "total model time, s (uncached calls)"),
                       ("prompt_tokens", "prompt tokens (all calls)"),
                       ("completion_tokens", "completion tokens (all calls)")):
        out.append(f"| {label} | " + " | ".join(str(summaries[x][key]) for x in names) + " |")
    out.append("")
    for x in names:
        out.append(f"**Disposition confusions, `{x}`** (gold -> predicted): " +
                   (", ".join(f"{k} ×{v}" for k, v in summaries[x]["confusion"].items()) or "none"))
        out.append("")

    text = "\n".join(out)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
