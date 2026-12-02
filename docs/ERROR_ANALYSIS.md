# Error analysis — Task 1 (call labelling)

All numbers below come from `evaluate.py` and `scripts/compare_runs.py` run on the files in this repository; `reports/comparison.md` / `.json` hold the generated tables.

## Submitted run

| Item | Value |
|---|---|
| Model | `qwen2.5:3b` (Qwen2.5 3B Instruct, 3.1B parameters, Q4_K_M), Ollama digest `357c53fb659c` |
| Server | Ollama 0.40.19, local, native `POST /api/chat` |
| Hardware | laptop, Intel Core i7-1360P, 16 GB RAM, integrated GPU only, so inference ran on the CPU |
| Settings | temperature 0, top_p 1, seed 7, num_ctx 16384, num_predict 4096, `format` = the extraction JSON schema (`aster_vale/output_schema.py`) |
| Records | 50 of 50 labelled, **0 failures, 0 fallbacks, 0 JSON repair turns** |
| Wall-clock | 15,483 s (4 h 18 min) for 50 calls; median 190 s per call |
| Tokens | 297,090 prompt + 34,801 completion = 331,891 (about 5,900 prompt tokens per call) |
| Cost | $0: the model runs locally, so there is no per-token charge |
| Files | `predictions/predictions_50.jsonl` (= `predictions_50_qwen2.5-3b.jsonl`), `reports/trace_50_qwen2.5-3b.jsonl` (per-call evidence, tokens, latency), `reports/run_50_qwen2.5-3b.log` |

## Accuracy

Scoring follows the contract: `sub_disposition` counts only when `disposition` is also right; label points use the 15/20/15/20 weights out of 70. The 15 holdout calls (`data/split.json`, seed 42) were never used for prompt examples.

| Split | disposition | sub_disposition | lead_quality | next_call_at | exact match | points /70 |
|---|---|---|---|---|---|---|
| all (50) | 82% | 40% | 78% | 16% | 10% | 35.2 |
| dev (35) | 83% | 40% | 74% | 17% | 9% | 35.0 |
| holdout (15) | 80% | 40% | 87% | 13% | 13% | 35.7 |

Dev and holdout agree within noise, so the fixed boundary examples are not overfitting the dev calls. The limit is the model, as the next section shows.

## Iterations

| # | What changed | Result | Why |
|---|---|---|---|
| 1 | Same prompts and rules on a hosted 120B open model (`openai/gpt-oss-120b`, through the brief's named provider) | **56.1 / 70**; disposition 94%, sub 62%, lead quality 96%, next_call_at 76%, exact match 58% (holdout 58.0 / 70, 60% exact) | The design works with a capable model. 9 of 50 records fell back to the safe default because the free tier hit its daily token quota, so the true number is higher |
| 2 | Switched the provider to Ollama only (the owner's decision: the run is local and needs no API key) and moved all provider code into `aster_vale/llm_client.py` | Ollama Cloud models refused with "add usage credits", so the run moved to a local model | No key or credits for hosted models |
| 3 | `qwen2.5:3b` with plain JSON mode | Broken JSON and invalid enum values (for example `next_step.primary`); repair turns pushed calls to about 12 min each | A 3B model cannot hold a 9-question nested schema from the prompt alone |
| 4 | Sent the extraction schema as Ollama `format` (grammar-constrained decoding) | **0 malformed outputs in 50 calls**, about 3 min per call | The decoder cannot emit a key or enum value outside the schema, so the repair loop is no longer needed |

The rules engine (`combine.py`, `timeparse.py`) was identical across iterations 1 and 4. The 21-point gap is the quality of the model's answers to Q1-Q9.

## Failure patterns (submitted 3B run)

**1. Missed vague postponements → next_call_at off by two days (16 of 42 next_call_at errors).** Gold is `call + 3 days 11:00` (F7: "call me later", "let me discuss with family") and the prediction is `call + 1 day 11:00`, because the model answered `vague_postponement = false`. Most of the other 26 come from patterns 2 and 5 (a date where gold is `null`, or the reverse), or from a postponement or callback time the model saw that gold does not use. The F-rules apply exactly every time, but to the wrong evidence.

**2. Confirmed consultations not recognised (8 of 9 disposition errors).** `Appointment Scheduled → Follow-up Required` ×8. In AVT-002 the agent offers slots ("one 9 o'clock slot, … a 1 o'clock slot"), the customer settles on a visit, and gold marks it booked. The 3B model treats slot offers as tentative and answers `appointment.confirmed = false`. Each miss costs four fields: the sub (Clinic Visit), lead quality (High → Medium), and a spurious callback date instead of `null`. This one pattern costs about 11 of the 35 lost points (8 records × 1.4 points each).

**3. Blocker mix-ups.** With the parent correct, 21 subs are still wrong. The model over-uses `treatment_concern` (17 predicted vs 5 gold) and swaps it with Current Treatment, Cost Concern and Travel Constraint. Its evidence spans are often generic ("Customer mentions her mother's knee pain…") rather than the line that carries the blocker.

**4. Lead quality.** 9 of 11 errors are `High → Medium`, a direct result of pattern 2. Without a confirmed consultation, High cannot apply.

**5. One false refusal.** AVT-022: a hesitant customer was read as a final refusal (`Not Interested / Explicit Refusal`). Gold is `Follow-up Required / Treatment Concern`.

Errors that did **not** occur: no schema violations, no invalid sub/parent pairs, no past `next_call_at`, and no hallucinated calendar dates. The model only copies time phrases, and Python resolves them.

## What would move the number

1. **A larger model behind the same code.** Iteration 1 shows the rules give 56+ points when the extraction is good. `qwen2.5:7b` is the next local step (`python run.py --model qwen2.5:7b ...`); a hosted 70B+ model reaches iteration 1's level in under a minute for all 50 calls.
2. **Split the single 9-question call into 2-3 focused calls** (appointment / refusal; blockers; callback timing). Small models lose accuracy on long multi-part instructions. The cost is about 2-3× tokens, which is still $0 locally.
3. **Targeted boundary examples for patterns 1 and 2** ("slot offered + customer picks it = confirmed"; "I'll think about it and call = vague postponement"), taken from dev calls only.
4. **Self-consistency on the two decisive booleans** (`appointment.confirmed`, `vague_postponement`): sample 3 times with seeds and take the majority. These two fields drive most of the lost points.

## Reproduce

```powershell
ollama pull qwen2.5:3b
python run.py --input data/input_50.jsonl --output predictions/predictions_50.jsonl --trace reports/trace_50.jsonl
python evaluate.py --pred predictions/predictions_50.jsonl --errors
python scripts/compare_runs.py --run "qwen2.5:3b=predictions/predictions_50_qwen2.5-3b.jsonl,reports/trace_50_qwen2.5-3b.jsonl" --out reports/comparison.md
```

Temperature 0 and a fixed seed make the run repeatable on the same Ollama build. CPU thread scheduling can still change an occasional token, so exact reruns may differ by a record or two. The iteration-1 output files are kept outside this repository. Its row above is quoted from that run's scored output.
