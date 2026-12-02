# Aster Vale Pain Clinic — call labelling + caller gender

Submission for the Forward Deployed Engineer transcript-labelling assignment (policy `assignment-v2`).

| Task | What it does | Entry point |
|---|---|---|
| 1. Call labelling | Predicts `disposition`, `sub_disposition`, `lead_quality`, `next_call_at` for each call with an open model served by Ollama + deterministic Python rules | `run.py` |
| 2. Caller gender | Predicts the gender of the customer speaking on the call with rules and Naive Bayes only (no transformer models) | `gender_run.py` |

## Results at a glance

| | Result |
|---|---|
| Task 1, all 50 calls (`qwen2.5:7b`) | **52.2 / 70 label points**: disposition 92%, sub-disposition 72%, lead quality 80%, next_call_at 60%, all four fields right on 40% of calls |
| Task 1, 15 held-out calls never used in prompts | 50.3 / 70 |
| Task 1 reliability | 50 / 50 calls labelled, 0 failures, 0 malformed model outputs (schema-constrained decoding) |
| Task 2, caller gender (no transformers) | 50 / 50 against a hand-made reference; ablations and a speaker-tag swap stress test below |
| Engineering | standard library only, 65 unit tests, CI on Python 3.10 and 3.12, every number reproducible from scripts in this repo |

Full write-up: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) (iterations, failure patterns by call id, runtime, tokens, cost).

> **Provider note.** The brief names Groq as the provider. This submission runs the model through Ollama instead, so the whole run is local and needs no API key. Everything model-specific sits in one module, `aster_vale/llm_client.py`; prompts, rules and output do not depend on the provider, so adding a Groq backend only touches that module (see [Next steps](#next-steps)).

## Quick start

Python 3.10+ and nothing else (standard library only; tested on CPython 3.12.10).

Running the model locally needs the [Ollama app](https://ollama.com/download), about 5 GB of disk for `qwen2.5:7b`, and 8 GB+ RAM. On a laptop CPU (Intel i7-1360P, no GPU) a call takes about 5 minutes, so all 50 calls take about 4-5 hours; any GPU is much faster. Answers are cached, so an interrupted run resumes where it stopped. The committed predictions and traces let you check every result without re-running the model.

```powershell
# needs the Ollama app running locally (https://ollama.com/download) and the model pulled once:
ollama pull qwen2.5:7b
python run.py --input data/input_50.jsonl --output predictions/predictions_50.jsonl --trace reports/trace_50.jsonl
python evaluate.py --pred predictions/predictions_50.jsonl --errors
python gender_run.py --input data/input_50.jsonl --output reports/gender_predictions.jsonl --reference data/gender_reference.jsonl --ablation
python -m unittest discover -s tests -t .
```

To use Ollama Cloud instead of the local app, set `OLLAMA_API_KEY` (read from the environment, never logged) and pass a cloud model, e.g. `--model gpt-oss:120b`. `OLLAMA_API_BASE` points the runner at any other Ollama server.

The evaluator's one command for unseen calls is:

```
python run.py --input <input.jsonl> --output <predictions.jsonl>
```

Each input line needs `transcript_id`, `call_started_at`, `timezone` and `transcript`. Any other field (for example gold labels) is dropped before the workflow sees the record. Output is one JSON object per line with exactly the five contract keys; `next_call_at` is an ISO timestamp with seconds and `+05:30`, or JSON `null`.

Useful flags: `--model`, `--num-ctx` (default 16384), `--reasoning-effort low|medium|high|none` (Ollama `think`), `--workers N` (default 1), `--cache-dir ''` (disable the response cache), `--trace file.jsonl` (per-record evidence, token usage and latency), `--env-file .env` (convenience; never overrides a key already in the environment), `--list-models`.

## Repository layout

```
run.py                     Task 1 runner: input JSONL -> prediction JSONL
scripts/run_until_done.sh  re-runs run.py until every record succeeds (quota / flaky-server helper)
scripts/compare_runs.py    side-by-side accuracy, tokens and latency for several runs (tables in docs/ERROR_ANALYSIS.md)
evaluate.py                scoring contract (sub only with correct parent), dev/holdout split, error list
gender_run.py              Task 2 runner + evaluation + ablations + label-swap stress test
prompts/system.md          system prompt (complete, final)
prompts/user.md            user prompt template
prompts/examples.md        fixed boundary examples, excerpts from dev-split training calls only
aster_vale/extract.py      prompt assembly, line numbering, JSON parsing, schema check, repair retries, cache
aster_vale/llm_client.py   Ollama HTTP client (stdlib, native /api/chat): server selection, retries, timeouts, usage
aster_vale/combine.py      deterministic disposition / sub / lead quality / next_call_at rules
aster_vale/timeparse.py    callback and consultation date-time resolver (F1-F12)
aster_vale/schema.py       label vocabulary + output-contract validation
aster_vale/gender/         Task 2: detector, name lexicon + char n-gram NB, speaker-role NB
data/                      50 calls (inputs, inputs+gold), fixed dev/holdout split, gender reference
predictions/               predictions for the 50 supplied calls
reports/                   traces, run logs, model comparison, gender predictions and evaluation
docs/ERROR_ANALYSIS.md     iterations, per-field accuracy, failure patterns, runtime, tokens, cost
tests/                     65 unit tests (policy examples EX1-EX6, F-rules, precedence, gender cues, Ollama client, schema, cache)
.github/workflows/         CI: unit tests on Python 3.10 + 3.12, gender evaluation, scoring
```

## Task 1 design

The hint in the brief is followed literally: the model answers small, evidence-backed questions, and Python combines the answers.

```
transcript --(line ids only)--> LLM (Ollama, JSON-schema-constrained output, temperature 0)
   Q1 meaningful conversation?    Q2 invalid reasons (wrong contact, test, no pain need, under 15, outside area)
   Q3 final refusal / do-not-contact?    Q4 mutually confirmed consultation? mode? replacement? when?
   Q5 final open blockers + primary    Q6 next step (information review / vague deferral)
   Q7 explicit vague postponement?    Q8 final acknowledged callback: status + spoken time spec(s)
   Q9 readiness (need unclear, exploratory only, deferral > 30 days)
        each with a short quoted evidence span and line id
            |
            v
Python (aster_vale/combine.py + timeparse.py)
   D6 precedence  Invalid > Not Interested > Appointment > Follow-up > Unable
   SUB tie-breaks (invalid order; blocker order; Specific Callback > Information > Vague > Further)
   LQ order       Not Qualified > Not Assessable > Low > High (offset 0-6) > Medium
   F-rules        callback resolution against call_started_at, F2 suppression, +3d vague / +1d fallbacks
   schema validation of every output record
```

The model never writes a calendar date. It copies what was said into a time spec (`{"day_kind": "tomorrow", "period": "evening"}`, `{"day_kind": "date", "day_of_month": 26}`, `{"day_kind": "in_n_minutes", "n": 15}`), and `timeparse.py` applies F4/F5/F6/F10/F11: weekday semantics, 1-7 means PM, part-of-day defaults, 11:00 default, earliest option of an accepted window, strictly-future check without repair. The same resolver gives the consultation date offset used for High vs Medium.

| Rule | Where it is enforced |
|---|---|
| PAIR, output contract | `schema.py` (`validate_prediction` runs on every record) |
| D1-D6 disposition + precedence | `combine.combine` |
| SUB definitions + tie-breaking | `combine._followup_sub`, `INVALID_ORDER`, `BLOCKER_ORDER` |
| LQ order and definitions | `combine._lead_quality` |
| F1 reference time, F5-F6, F10-F11 | `timeparse.resolve_spec`, `resolve_clock`, `resolve_earliest` |
| F2 suppression, F3/F9 final acknowledged callback, F7/F8 fallbacks | `combine.combine` + prompt Q7/Q8 |
| EX1-EX6 boundary examples | `tests/test_combine.py`, `tests/test_timeparse.py` |

### Generation settings

| Setting | Value |
|---|---|
| Provider / endpoint | Ollama, native `POST /api/chat`. Server: `OLLAMA_API_BASE` if set; else Ollama Cloud (`https://ollama.com`) when `OLLAMA_API_KEY` is set; else the local app at `http://127.0.0.1:11434` |
| Model ID | `qwen2.5:7b` (Qwen2.5 7B Instruct, open-weight, 7.6B parameters, Q4_K_M as served by Ollama, digest `845dbda0ea48`; default). The exact id and digest used for the submitted predictions are in `docs/ERROR_ANALYSIS.md` |
| temperature / top_p / seed | 0 / 1 / 7 (Ollama `options`) |
| think | not sent by default (qwen2.5 has no thinking mode); `--reasoning-effort` maps to Ollama `think` (levels for gpt-oss, on/off for others) |
| num_predict | 4096 |
| num_ctx | 16384 (a prompt is about 6K tokens, so Ollama's 4K default context would silently cut it) |
| format | the extraction JSON schema (`aster_vale/output_schema.py`), so Ollama's grammar-constrained decoding can only emit valid keys and enum values; `"json"` mode is the fallback |
| HTTP timeout | 1800 s per request (CPU inference takes minutes per call) |
| Retries | up to 5 attempts on 429/5xx/network errors; waits for `Retry-After`, else exponential backoff 2 s → 90 s cap, plus jitter; 4xx client errors are not retried; a quota or no-credits answer fails fast |
| JSON repair | tolerant parser (code fences, think blocks, outermost object); on schema problems the model is asked to correct its JSON, up to 2 repair turns |
| Failure fallback | if a record still fails, it is written as `Follow-up Required / Further Discussion / Medium / call+1d 11:00`, reported on stderr and in the trace, and the run exits non-zero |
| Concurrency | 1 worker by default (one local model saturates the CPU) |
| Cache | `.cache/llm/<sha256(request)>.json`: the model's own answer for an identical request (messages + model, temperature, top_p, seed, think, JSON mode, num_ctx). It never stores gold labels; delete it or pass `--cache-dir ''` for a cold run. Not committed. |
| Cost | none per token: the model runs locally (Ollama Cloud bills by plan, not per token), so the run summary reports tokens and wall-clock time and leaves `estimated_cost_usd` null |

### Prompt ownership

Everything sent to the model is in `prompts/`: the system prompt, the user template, and twelve fixed boundary examples. The examples are short excerpts taken only from the 35-call dev split (`data/split.json`, stratified, seed 42), so the 15 holdout calls are never shown to the model. Preprocessing adds `L001`-style line ids and nothing else; wording and speaker labels are unchanged. There are no lookups by id, hash or personal details.

### Task 1 results

Submitted run: `qwen2.5:7b` on a laptop CPU, all 50 calls labelled with 0 failures and 0 JSON repairs, median 4.96 min per call, 320,852 tokens, $0.

| Model | Split | disposition | sub | lead quality | next_call_at | exact | points /70 |
|---|---|---|---|---|---|---|---|
| **qwen2.5:7b (submitted)** | all (50) | **92%** | **72%** | **80%** | **60%** | **40%** | **52.2** |
| qwen2.5:7b | holdout (15) | 87% | 73% | 80% | 53% | 47% | 50.3 |

The 7B score is close to the 56.1 / 70 that a hosted 120B model reached with the same code (iteration 1). So the rules engine is sound and extraction quality sets the score. The 7B model's main remaining error is missing a vague postponement, which gives a callback at +1 day where the answer key has +3 days (10 of 20 next_call_at errors). [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) covers the iterations, failure patterns with record ids, runtime, tokens, cost, and what would raise the score.

## Task 2: caller gender without transformers

`aster_vale/gender/` scores evidence in log-odds (positive = male):

1. **Vocative honorifics from the agent** (`Yes sir`, `Okay Farina ma'am`). Referential uses are filtered by the neighbouring words: `the madam will tell you`, `for Ma'am and Sir` (the parents), `sir was saying`. Honorifics the caller uses describe the agent and are ignored. Weight: `4·tanh((sir − ma'am)/3)`.
2. **Titles** the agent uses: `Mr. Naren`, `Miss Kavita` (±2.5).
3. **The caller's own name**: `My name is Zayan`, `I am Meera speaking`, or the answer to the agent's "your good name?". Agent names and patient-name answers (`patient's name`, `father's name`) are excluded. Names are looked up in a curated Indian first-name lexicon; unseen names use a character 2-4-gram multinomial Naive Bayes trained on that lexicon, and unisex names (Kiran, Manpreet) abstain.
4. **Relational self-reference**: caller `my husband` → female, `my wife` → male, `I am Renu's husband speaking` → male; agent `your husband` → female. Self-descriptions and romanised Hindi verb endings (`karungi`/`karunga`) are also counted.
5. **Speaker-role correction**: a word n-gram Naive Bayes is trained on the exported Agent/Customer tags. If the Customer-tagged lines as a whole read more like the agent, every tag in that call is swapped. Per-line flipping was tried and rejected; see results.

The decision is `Male` if score ≥ 1, `Female` if score ≤ −1, else `Unknown`, with `confidence = sigmoid(score)`, the top evidence lines, and a `multiple_speakers_suspected` flag when strong cues point both ways (for example a spouse taking over the phone).

Gender is not among the gold labels, so `data/gender_reference.jsonl` holds my own annotation of all 50 calls, each with the evidence it rests on. Because the reference came from the same cues the detector uses, the full-system number is optimistic; the ablations and stress test are the more informative part.

| Variant | Accuracy | Coverage | Notes |
|---|---|---|---|
| Full system | 50/50 | 100% | AVT-008 flagged `multiple_speakers_suspected` (husband and wife both speak) |
| Honorifics only | 47/50 | 94% | misses AVT-039 / AVT-049 (agent never says sir/ma'am) and the mixed-speaker AVT-008 |
| Names only | 22/50 | 46% | 95.7% correct when it decides |
| Relations only | 11/50 | 22% | 100% correct when it decides |
| Without honorifics | 31/50 | 62% | 100% correct when it decides |
| All Agent/Customer tags swapped, transcript-level correction | 50/50 | 100% | the swap detector undoes it |
| All tags swapped, no correction | 22/50 | 74% | shows why role handling matters |

Reproduce: `python gender_run.py --input data/input_50.jsonl --output reports/gender_predictions.jsonl --reference data/gender_reference.jsonl --ablation --report reports/gender_eval.json`.

Known limits: calls where two family members share the phone get one label (the stronger side) plus the flag; a call with no honorific, title, name or relation abstains as `Unknown` rather than guessing; the name lexicon is India-centric.

## Next steps

1. **Groq provider option**, as the brief asks: a second client behind the same interface, selected when `GROQ_API_KEY` is set, so a reviewer can run all 50 calls in minutes instead of hours. The same pipeline on a hosted 120B model already scored 56.1 / 70 in iteration 1.
2. **Vague postponements**, the largest remaining error (10 of 20 wrong `next_call_at` values): a focused yes/no question or a majority vote over 3 seeds for that one field.
3. **Cache-friendly prompt order**: move the fixed examples ahead of the per-call metadata, so more of each prompt is reused from Ollama's cache (about 15% faster on CPU).

## Data handling

`data/` holds the 50 de-identified transcripts supplied in the candidate workbook, used unchanged. No API keys or other secrets are stored in this repository: keys are read from the environment only, and `.env` and `.cache/` are gitignored.
