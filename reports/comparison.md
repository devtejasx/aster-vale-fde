| Metric | `qwen2.5:3b` |
|---|---|
| all (50) disposition | 82% |
| all (50) sub_disposition | 40% |
| all (50) lead_quality | 78% |
| all (50) next_call_at | 16% |
| all (50) **exact match** | **10%** |
| all (50) label points /70 | 35.2 |
| dev (35) disposition | 83% |
| dev (35) sub_disposition | 40% |
| dev (35) lead_quality | 74% |
| dev (35) next_call_at | 17% |
| dev (35) **exact match** | **9%** |
| dev (35) label points /70 | 35.0 |
| holdout (15) disposition | 80% |
| holdout (15) sub_disposition | 40% |
| holdout (15) lead_quality | 87% |
| holdout (15) next_call_at | 13% |
| holdout (15) **exact match** | **13%** |
| holdout (15) label points /70 | 35.67 |
| records that fell back to the safe default | 0 |
| JSON repair turns | 0 |
| median seconds per call (uncached) | 190.3 |
| total model time, s (uncached calls) | 15482.7 |
| prompt tokens (all calls) | 297090 |
| completion tokens (all calls) | 34801 |

**Disposition confusions, `qwen2.5:3b`** (gold -> predicted): Appointment Scheduled -> Follow-up Required ×8, Follow-up Required -> Not Interested ×1

