| Metric | `qwen2.5:7b` |
|---|---|
| all (50) disposition | 92% |
| all (50) sub_disposition | 72% |
| all (50) lead_quality | 80% |
| all (50) next_call_at | 60% |
| all (50) **exact match** | **40%** |
| all (50) label points /70 | 52.2 |
| dev (35) disposition | 94% |
| dev (35) sub_disposition | 71% |
| dev (35) lead_quality | 80% |
| dev (35) next_call_at | 63% |
| dev (35) **exact match** | **37%** |
| dev (35) label points /70 | 53.0 |
| holdout (15) disposition | 87% |
| holdout (15) sub_disposition | 73% |
| holdout (15) lead_quality | 80% |
| holdout (15) next_call_at | 53% |
| holdout (15) **exact match** | **47%** |
| holdout (15) label points /70 | 50.33 |
| records that fell back to the safe default | 0 |
| JSON repair turns | 0 |
| median seconds per call (uncached) | 297.7 |
| total model time, s (uncached calls) | 24956.5 |
| prompt tokens (all calls) | 297090 |
| completion tokens (all calls) | 23762 |

**Disposition confusions, `qwen2.5:7b`** (gold -> predicted): Appointment Scheduled -> Follow-up Required ×1, Follow-up Required -> Appointment Scheduled ×1, Follow-up Required -> Invalid Lead ×1, Not Interested -> Follow-up Required ×1

