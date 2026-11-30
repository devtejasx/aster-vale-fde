#!/usr/bin/env python3
"""Convert the candidate workbook's "50 Labeled Calls" tab to JSONL.

    python scripts/xlsx_to_jsonl.py "FDE Hiring Assignment - Aster Vale Pain Clinic - Candidate.xlsx"

Writes data/labeled_50.jsonl (inputs + gold) and data/input_50.jsonl (input
contract fields only). Multiline transcripts are preserved verbatim and the sheet
literal "null" becomes JSON null. Requires openpyxl.
"""
import json
import sys
from pathlib import Path

import openpyxl

INPUT_FIELDS = ("transcript_id", "call_started_at", "timezone", "transcript")

src = Path(sys.argv[1])
out_dir = Path(__file__).resolve().parents[1] / "data"
wb = openpyxl.load_workbook(src, read_only=True)
rows = list(wb["50 Labeled Calls"].iter_rows(values_only=True))
header = [str(h).strip() for h in rows[0]]
out_dir.mkdir(exist_ok=True)
n = 0
with open(out_dir / "labeled_50.jsonl", "w", encoding="utf-8", newline="\n") as full, \
        open(out_dir / "input_50.jsonl", "w", encoding="utf-8", newline="\n") as inp:
    for r in rows[1:]:
        if not any(r):
            continue
        d = dict(zip(header, r))
        for k, v in d.items():
            if isinstance(v, str) and v.strip().lower() == "null":
                d[k] = None
        full.write(json.dumps(d, ensure_ascii=False) + "\n")
        inp.write(json.dumps({k: d[k] for k in INPUT_FIELDS}, ensure_ascii=False) + "\n")
        n += 1
print(f"wrote {n} records to {out_dir}")
