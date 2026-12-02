| Metric | `qwen2.5:3b` | `qwen2.5:7b` |
|---|---|---|
| all (50) disposition | 82% | 92% |
| all (50) sub_disposition | 40% | 72% |
| all (50) lead_quality | 78% | 80% |
| all (50) next_call_at | 16% | 60% |
| all (50) **exact match** | **10%** | **40%** |
| all (50) label points /70 | 35.2 | 52.2 |
| dev (35) disposition | 83% | 94% |
| dev (35) sub_disposition | 40% | 71% |
| dev (35) lead_quality | 74% | 80% |
| dev (35) next_call_at | 17% | 63% |
| dev (35) **exact match** | **9%** | **37%** |
| dev (35) label points /70 | 35.0 | 53.0 |
| holdout (15) disposition | 80% | 87% |
| holdout (15) sub_disposition | 40% | 73% |
| holdout (15) lead_quality | 87% | 80% |
| holdout (15) next_call_at | 13% | 53% |
| holdout (15) **exact match** | **13%** | **47%** |
| holdout (15) label points /70 | 35.67 | 50.33 |
| records that fell back to the safe default | 0 | 0 |
| JSON repair turns | 0 | 0 |
| median seconds per call (uncached) | 190.3 | 297.7 |
| total model time, s (uncached calls) | 15482.7 | 24956.5 |
| prompt tokens (all calls) | 297090 | 297090 |
| completion tokens (all calls) | 34801 | 23762 |

**Disposition confusions, `qwen2.5:3b`** (gold -> predicted): Appointment Scheduled -> Follow-up Required ×8, Follow-up Required -> Not Interested ×1

**Disposition confusions, `qwen2.5:7b`** (gold -> predicted): Appointment Scheduled -> Follow-up Required ×1, Follow-up Required -> Appointment Scheduled ×1, Follow-up Required -> Invalid Lead ×1, Not Interested -> Follow-up Required ×1

