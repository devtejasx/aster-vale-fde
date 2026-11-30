# Aster Vale Pain Clinic — call labelling + caller gender

Submission for the Forward Deployed Engineer transcript-labelling assignment (policy `assignment-v2`).

| Task | What it does | Entry point |
|---|---|---|
| 1. Call labelling | Predicts `disposition`, `sub_disposition`, `lead_quality`, `next_call_at` for each call with an open model on Groq + deterministic Python rules | `run.py` |
| 2. Caller gender | Predicts the gender of the customer speaking on the call with rules and Naive Bayes only (no transformer models) | `gender_run.py` |

## Quick start

Python 3.10+ and nothing else (standard library only; tested on CPython 3.12.10).

```powershell
$env:GROQ_API_KEY = "gsk_..."          # read from the environment, never logged
python run.py --input data/input_50.jsonl --output predictions/predictions_50.jsonl --trace reports/trace_50.jsonl
python evaluate.py --pred predictions/predictions_50.jsonl --errors
python gender_run.py --input data/input_50.jsonl --output reports/gender_predictions.jsonl --reference data/gender_reference.jsonl --ablation
python -m unittest discover -s tests -t .
```

bash equivalent: `GROQ_API_KEY=gsk_... python run.py --input data/input_50.jsonl --output predictions/predictions_50.jsonl`.

The evaluator's one command for unseen calls is:

```
python run.py --input <input.jsonl> --output <predictions.jsonl>
```

Each input line needs `transcript_id`, `call_started_at`, `timezone` and `transcript`. Any other field (for example gold labels) is dropped before the workflow sees the record. Output is one JSON object per line with exactly the five contract keys; `next_call_at` is an ISO timestamp with seconds and `+05:30`, or JSON `null`.

Useful flags: `--model`, `--reasoning-effort low|medium|high|none`, `--workers N` (default 2), `--cache-dir ''` (disable the response cache), `--trace file.jsonl` (per-record evidence, token usage and latency), `--env-file .env` (convenience; never overrides a real `GROQ_API_KEY`), `--list-models`.

## Repository layout

```
run.py                     Task 1 runner: input JSONL -> prediction JSONL
evaluate.py                scoring contract (sub only with correct parent), dev/holdout split, error list
gender_run.py              Task 2 runner + evaluation + ablations + label-swap stress test
prompts/system.md          system prompt (complete, final)
prompts/user.md            user prompt template
prompts/examples.md        fixed boundary examples, excerpts from dev-split training calls only
aster_vale/extract.py      prompt assembly, line numbering, JSON parsing, schema check, repair retries, cache
aster_vale/groq_client.py  stdlib HTTP client: retries, Retry-After, timeouts, usage, price table
aster_vale/combine.py      deterministic disposition / sub / lead quality / next_call_at rules
aster_vale/timeparse.py    callback and consultation date-time resolver (F1-F12)
aster_vale/schema.py       label vocabulary + output-contract validation
aster_vale/gender/         Task 2: detector, name lexicon + char n-gram NB, speaker-role NB
data/                      50 calls (inputs, inputs+gold), fixed dev/holdout split, gender reference
predictions/               predictions for the 50 supplied calls
reports/                   traces, metrics, gender predictions and evaluation
docs/ERROR_ANALYSIS.md     iterations, per-field accuracy, failure patterns, runtime, tokens, cost
tests/                     49 unit tests (policy boundary examples EX1-EX6, F-rules, precedence, gender cues)
```

## Task 1 design

The hint in the brief is followed literally: the model answers small, evidence-backed questions, and Python combines the answers.

```
transcript --(line ids only)--> LLM (Groq, JSON mode, temperature 0)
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
| Provider / endpoint | Groq, `https://api.groq.com/openai/v1/chat/completions` |
| Model ID | `openai/gpt-oss-120b` (default; open-weight). See `docs/ERROR_ANALYSIS.md` for the exact id used for the submitted predictions. |
| temperature / top_p / seed | 0 / 1 / 7 |
| reasoning_effort | `medium` (sent only to reasoning models: gpt-oss, qwen3) |
| max_completion_tokens | 8000 |
| response_format | `{"type": "json_object"}` |
| HTTP timeout | 120 s per request |
| Retries | up to 6 attempts on 429/5xx/network errors, exponential backoff 2 s → 60 s cap with jitter, `Retry-After` honoured; 4xx client errors are not retried |
| JSON repair | tolerant parser (code fences, think blocks, outermost object); on schema problems the model is asked to correct its JSON, up to 2 repair turns |
| Failure fallback | if a record still fails, it is written as `Follow-up Required / Further Discussion / Medium / call+1d 11:00`, reported on stderr and in the trace, and the run exits non-zero |
| Concurrency | 2 workers (rate-limit friendly) |
| Cache | `.cache/llm/<sha256(request)>.json`: the model's own answer for an identical request (prompt + transcript + settings). It never stores gold labels; delete it or pass `--cache-dir ''` for a cold run. Not committed. |

### Prompt ownership

Everything sent to the model is in `prompts/`: the system prompt, the user template, and twelve fixed boundary examples. The examples are short excerpts taken only from the 35-call dev split (`data/split.json`, stratified, seed 42), so the 15 holdout calls are never shown to the model. Preprocessing adds `L001`-style line ids and nothing else; wording and speaker labels are unchanged. There are no lookups by id, hash or personal details.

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

## Data handling

The data files contain the hiring team's de-identified transcripts. Keep this repository private and do not share it beyond the hiring team. `.env` and `.cache/` are gitignored, and no API key is stored anywhere in the repository.
