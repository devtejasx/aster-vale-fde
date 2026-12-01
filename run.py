#!/usr/bin/env python3
"""Label call transcripts: input JSONL -> prediction JSONL.

    python run.py --input data/input_50.jsonl --output predictions.jsonl

Each input line needs transcript_id, call_started_at, timezone, transcript.
Any other fields (e.g. gold labels) are dropped before the workflow sees the record.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from aster_vale import POLICY_VERSION, __version__
from aster_vale.combine import combine
from aster_vale.extract import extract
from aster_vale.llm_client import GenerationSettings, LLMError, chat, estimate_cost, list_models
from aster_vale.schema import OUTPUT_KEYS, validate_prediction
from aster_vale.timeparse import fallback, fmt, parse_call_start

INPUT_FIELDS = ("transcript_id", "call_started_at", "timezone", "transcript")
ENV_KEYS = ("OLLAMA_API_KEY", "OLLAMA_API_BASE")


def load_env_file(path: Path) -> None:
    """Fill API keys from a KEY=VALUE file without overriding the real environment."""
    import os

    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        key = key.strip()
        if sep and key in ENV_KEYS and not os.environ.get(key):
            os.environ[key] = value.strip().strip('"').strip("'")


def safe_default(rec: dict) -> dict:
    """Last-resort output when the LLM is unreachable, so the record stays parseable."""
    ref = parse_call_start(rec["call_started_at"])
    return {
        "disposition": "Follow-up Required",
        "sub_disposition": "Further Discussion",
        "lead_quality": "Medium",
        "next_call_at": fmt(fallback(ref, 1)),
    }


def process(rec: dict, settings, cache_dir, trace_out: bool, chat_fn) -> tuple[dict, dict]:
    rec = {k: rec.get(k) for k in INPUT_FIELDS}  # input contract: only these fields
    t0 = time.monotonic()
    info: dict = {"transcript_id": rec["transcript_id"]}
    try:
        ext, meta = extract(rec, settings, cache_dir=cache_dir, chat_fn=chat_fn)
        labels, trace = combine(ext, rec["call_started_at"])
        info.update(meta=meta, trace=trace)
        if trace_out:
            info["extraction"] = ext
    except (LLMError, ValueError, KeyError) as e:
        labels = safe_default(rec)
        info.update(error=str(e), meta={"usage": {}})
    pred = {"transcript_id": str(rec["transcript_id"]), **labels}
    pred = {k: pred[k] for k in OUTPUT_KEYS}
    errs = validate_prediction(pred)
    if errs:  # should be impossible; keep the record parseable and visible
        info["validation_errors"] = errs
    info["wall_s"] = round(time.monotonic() - t0, 2)
    return pred, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="input JSONL path")
    ap.add_argument("--output", help="prediction JSONL path")
    ap.add_argument("--list-models", action="store_true", help="print the model ids the Ollama server offers and exit")
    ap.add_argument("--model", default=GenerationSettings.model, help="Ollama model id")
    ap.add_argument("--num-ctx", type=int, default=GenerationSettings.num_ctx, help="context window in tokens")
    ap.add_argument("--reasoning-effort", default=None,
                    help="Ollama think: low|medium|high (gpt-oss), on (others), none = off; omit for the model default")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests")
    ap.add_argument("--cache-dir", default=".cache/llm", help="response cache dir; '' disables")
    ap.add_argument("--trace", default=None, help="optional JSONL with extraction evidence + usage per record")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--env-file", default=None,
                    help="optional KEY=VALUE file; fills OLLAMA_API_KEY / OLLAMA_API_BASE only if not already in the environment")
    args = ap.parse_args(argv)
    if args.env_file:
        load_env_file(Path(args.env_file))
    if args.list_models:
        print("\n".join(list_models()))
        return 0
    if not args.input or not args.output:
        ap.error("--input and --output are required")

    settings = GenerationSettings(
        model=args.model,
        num_ctx=args.num_ctx,
        reasoning_effort=args.reasoning_effort or None,
    )
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    records = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if args.limit:
        records = records[: args.limit]
    seen = set()
    for r in records:
        if r["transcript_id"] in seen:
            print(f"warning: duplicate transcript_id {r['transcript_id']}", file=sys.stderr)
        seen.add(r["transcript_id"])

    t0 = time.monotonic()
    results: dict[int, tuple[dict, dict]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process, r, settings, cache_dir, bool(args.trace), chat): i for i, r in enumerate(records)}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            results[i] = fut.result()
            pred, info = results[i]
            status = "ERROR " + info["error"][:120] if "error" in info else "ok"
            print(f"[{n}/{len(records)}] {pred['transcript_id']}: {pred['disposition']} / "
                  f"{pred['sub_disposition']} / {pred['lead_quality']} / {pred['next_call_at']}  ({status})",
                  file=sys.stderr)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for i in range(len(records)):
            f.write(json.dumps(results[i][0], ensure_ascii=False) + "\n")

    pt = sum(int(results[i][1].get("meta", {}).get("usage", {}).get("prompt_tokens", 0)) for i in results)
    ct = sum(int(results[i][1].get("meta", {}).get("usage", {}).get("completion_tokens", 0)) for i in results)
    cached = sum(1 for i in results if results[i][1].get("meta", {}).get("cached"))
    errors = sum(1 for i in results if "error" in results[i][1])
    cost = estimate_cost(settings.model, pt, ct)
    summary = {
        "policy_version": POLICY_VERSION, "runner_version": __version__, "provider": "ollama",
        "settings": settings.to_dict(), "records": len(records), "errors": errors,
        "cached_records": cached, "prompt_tokens": pt, "completion_tokens": ct,
        "estimated_cost_usd": None if cost is None else round(cost, 4),
        "wall_clock_s": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary, indent=1), file=sys.stderr)
    if args.trace:
        with open(args.trace, "w", encoding="utf-8", newline="\n") as f:
            for i in range(len(records)):
                f.write(json.dumps(results[i][1], ensure_ascii=False) + "\n")
            f.write(json.dumps({"summary": summary}) + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
