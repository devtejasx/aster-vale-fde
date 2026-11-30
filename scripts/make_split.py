"""Create a fixed, stratified dev/holdout split of the 50 labelled calls (seed 42).

Prompt examples may only be drawn from the dev split; holdout is reported separately.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(root / "data" / "labeled_50.jsonl", encoding="utf-8")]
rng = random.Random(42)
groups = defaultdict(list)
for r in rows:
    groups[(r["disposition"], r["sub_disposition"])].append(r["transcript_id"])
holdout = []
for key in sorted(groups):
    ids = sorted(groups[key])
    rng.shuffle(ids)
    k = round(len(ids) * 0.3)
    holdout += ids[:k]
split = {"seed": 42, "holdout": sorted(holdout), "dev": sorted(r["transcript_id"] for r in rows if r["transcript_id"] not in holdout)}
(root / "data" / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
print(len(split["dev"]), len(split["holdout"]), split["holdout"])
