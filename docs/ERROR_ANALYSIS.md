# Error analysis — Task 1 (call labelling)

All numbers below come from `evaluate.py` and `scripts/compare_runs.py` run on the files in this repository. `reports/comparison.md` / `.json` hold the generated tables.

## Submitted run

| Item | Value |
|---|---|
| Model | `qwen2.5:7b` (Qwen2.5 7B Instruct, 7.6B parameters, Q4_K_M), Ollama digest `845dbda0ea48` |
| Server | Ollama 0.40.19, local, native `POST /api/chat` |
| Hardware | laptop, Intel Core i7-1360P, 16 GB RAM, integrated GPU only, so inference ran on the CPU (8 threads) |
| Settings | temperature 0, top_p 1, seed 7, num_ctx 16384, num_predict 4096, `format` = the extraction JSON schema (`aster_vale/output_schema.py`) |
| Records | 50 of 50 labelled, **0 failures, 0 fallbacks, 0 JSON repair turns** |
| Runtime | median 298 s per call; about 4.8 h of compute for 50 calls. The logged wall-clock is 24,957 s, but that includes 2 h 7 min when the laptop slept on low battery mid-run. The in-flight request survived the sleep, so no call was lost. |
| Tokens | 297,090 prompt + 23,762 completion = 320,852 (about 5,900 prompt tokens per call) |
| Cost | $0: the model runs locally, so there is no per-token charge |
| Files | `predictions/predictions_50.jsonl` (= `predictions_50_qwen2.5-7b.jsonl`), `reports/trace_50_qwen2.5-7b.jsonl` (per-call evidence, tokens, latency), `reports/run_50_qwen2.5-7b.log` |

## Accuracy

Scoring follows the contract: `sub_disposition` counts only when `disposition` is also right; label points use the 15/20/15/20 weights out of 70. The 15 holdout calls (`data/split.json`, seed 42) were never used for prompt examples.

| Model | Split | disposition | sub_disposition | lead_quality | next_call_at | exact match | points /70 |
|---|---|---|---|---|---|---|---|
| **qwen2.5:7b** | all (50) | **92%** | **72%** | **80%** | **60%** | **40%** | **52.2** |
| qwen2.5:7b | dev (35) | 94% | 71% | 80% | 63% | 37% | 53.0 |
| qwen2.5:7b | holdout (15) | 87% | 73% | 80% | 53% | 47% | 50.3 |
| qwen2.5:3b | all (50) | 82% | 40% | 78% | 16% | 10% | 35.2 |
| qwen2.5:3b | dev (35) | 83% | 40% | 74% | 17% | 9% | 35.0 |
| qwen2.5:3b | holdout (15) | 80% | 40% | 87% | 13% | 13% | 35.7 |

Both runs use the same prompts, rules, schema and settings; only `--model` differs. Dev and holdout scores are close for each model, so the fixed boundary examples are not overfitting the dev calls. With 15 holdout calls, one call moves exact match by 6.7 points.

## Iterations

| # | What changed | Result | Why |
|---|---|---|---|
| 1 | Same prompts and rules on a hosted 120B open model (`openai/gpt-oss-120b`, through the brief's named provider) | 56.1 / 70; disposition 94%, sub 62%, lead quality 96%, next_call_at 76%, exact match 58% | The design works with a capable model. 9 of 50 records fell back to the safe default because the free tier hit its daily token quota |
| 2 | Switched the provider to Ollama only (the owner's decision: the run is local and needs no API key); all provider code moved into `aster_vale/llm_client.py` | Ollama Cloud models refused with "add usage credits", so the run moved to local models | No key or credits for hosted models |
| 3 | `qwen2.5:3b` with plain JSON mode | Broken JSON and invalid enum values; repair turns pushed calls to about 12 min each | A 3B model cannot hold a 9-question nested schema from the prompt alone |
| 4 | Sent the extraction schema as Ollama `format` (grammar-constrained decoding) | `qwen2.5:3b`: 0 malformed outputs in 50 calls, about 3 min per call, **35.2 / 70** | The decoder cannot emit a key or enum value outside the schema, so the repair loop is no longer needed |
| 5 | `qwen2.5:7b`, nothing else changed | **52.2 / 70**: sub-disposition 40% → 72%, next_call_at 16% → 60%, exact match 10% → 40% | A larger model answers Q1-Q9 more accurately; the deterministic layer stays the same |

The rules engine (`combine.py`, `timeparse.py`) was identical in every iteration. The score moves only with the quality of the model's answers to Q1-Q9.

## Failure patterns (submitted 7B run)

**1. Missed vague postponements → next_call_at off by two days (10 of 20 next_call_at errors).** In these 10 calls gold is `call + 3 days 11:00` (F7: "let me think and call you", "after I talk to family"), but the model answered `vague_postponement = false`. The rules then fall back to `call + 1 day`. Examples: AVT-003, AVT-007, AVT-013, AVT-018, AVT-020, AVT-025, AVT-031, AVT-034, AVT-043. Two calls go the other way: the model saw a postponement where gold resolves an agreed next-day callback. 3B had 16 of these.

**2. Booked consultations are now found (1 miss, down from 8).** 3B called 8 booked visits "Follow-up Required". 7B gets 11 of 12 appointments right (AVT-002, -008, -021, -027, -037, -045 and others). The remaining miss is AVT-009. There is also one false positive, AVT-041: slots were discussed but never fixed.

**3. Three single-call mistakes:**
- **AVT-010:** an explicit refusal was read as a cost-related follow-up.
- **AVT-046:** a customer far from the clinic was marked `Invalid Lead / Outside Service Area`. Gold treats it as a travel blocker on a valid lead (Follow-up / Travel Constraint).
- **AVT-009:** the missed appointment from pattern 2.

**4. Sub-disposition on correct parents (10 errors, spread thin).** No pair repeats. The errors involve blocker precedence ("Treatment Concern" chosen over Current Treatment, Information Requested, Further Discussion or Vague Deferral) and calls that raise several blockers. 3B had 21 such errors and a strong "Treatment Concern" bias.

**5. Lead quality (10 errors, mixed).** High → Medium ×3, Low → Not Assessable ×2, Medium → Low ×2, and one each of Low → Medium, Medium → High, Medium → Not Qualified. The last two come from the AVT-041 and AVT-046 disposition errors. The rest turn on readiness judgements (`need_or_willingness_unclear`, `exploratory_only`, consultation offset), which the model answers less reliably than the factual questions.

Errors that did **not** occur: no schema violations, no invalid sub/parent pairs, no past `next_call_at`, and no hallucinated calendar dates. The model only copies time phrases (AVT-047's "14:26" was resolved exactly), and Python resolves them.

## What would move the number

1. **Vague postponement, the biggest single lever (about 10 next_call_at points).** Options: a dedicated yes/no call for Q7 alone, two more boundary examples from dev calls, or self-consistency (3 seeds, majority vote) on this one boolean.
2. **A larger model behind the same code.** The progression 35.2 (3B) → 52.2 (7B) → 56.1 (120B, with 9 quota fallbacks) shows the code scales with the model. `qwen2.5:14b` fits in 16 GB RAM at roughly 2× the 7B time.
3. **Split the single 9-question call into 2-3 focused calls** (appointment / refusal; blockers; callback timing). Shorter instructions help small models; the cost is 2-3× tokens, still $0 locally.
4. **Speed.** About 45% of each prompt (the system prompt) is reused from Ollama's prompt cache between calls. Moving the fixed examples ahead of the per-call metadata would make about 60% reusable and cut about 15% of runtime. The integrated GPU (Vulkan) is another option once Ollama supports it reliably.

## Reproduce

```powershell
ollama pull qwen2.5:7b
python run.py --input data/input_50.jsonl --output predictions/predictions_50.jsonl --trace reports/trace_50.jsonl
python evaluate.py --pred predictions/predictions_50.jsonl --errors
python scripts/compare_runs.py --run "qwen2.5:3b=predictions/predictions_50_qwen2.5-3b.jsonl,reports/trace_50_qwen2.5-3b.jsonl" --run "qwen2.5:7b=predictions/predictions_50_qwen2.5-7b.jsonl,reports/trace_50_qwen2.5-7b.jsonl" --out reports/comparison.md
```

Temperature 0 and a fixed seed make runs repeatable on the same Ollama build. CPU thread scheduling can still change an occasional token, so an exact rerun may differ by a record or two. The iteration-1 output files are kept outside this repository; its row above is quoted from that run's scored output.
