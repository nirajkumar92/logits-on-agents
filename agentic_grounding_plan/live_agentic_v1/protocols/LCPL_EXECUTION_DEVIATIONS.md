# LCPL execution deviations and non-outcome scheduling decisions

Status: append-only execution record for
`lcpl_rank_matched_v4_modular`. This record was written before the affected
FIT items received protected evaluation and before any FIT calibration, DEV
selection, or TEST access.

## 2026-11-22: two-process MLX throughput benchmark

The formal study was initially scheduled with one MLX inference process on the
16 GB Apple M4 host. To determine whether independent models could safely use
otherwise idle compute, two small-model processes were run concurrently on
disjoint, already-frozen FIT items. The tasks, prompts, models, seeds, actor
logic, evidence branches, and output schema were unchanged. The resulting
actor artifacts are therefore retained for all prespecified uncertainty,
choice, causal-branch, calibration, DEV-selection, and eventual policy
analyses.

The benchmark established that the integrated GPU time-sliced rather than
increasing total throughput. The three Gemma 3 1B episodes below rose from an
approximately 29-second single-worker mean to 92--145 seconds. The first two
Gemma 2 2B episodes overlapped the 1B process; the second was only partly
concurrent and has a 492-second wall time. After the 1B process exited, the
third 2B episode (`django__django-11742`) completed alone in 84 seconds and is
not marked as affected.

Affected completed actor artifacts:

| Model | Task | Actor artifact SHA-256 | Recorded wall seconds |
|---|---|---|---:|
| `gemma3-1b` | `django__django-12747` | `aa0bbab0bd33c8e32c8370847409ec1ef75bcce028aa7bba7feea71476a8fee8` | 92.313 |
| `gemma3-1b` | `django__django-12856` | `48a8bb8fac9ed8843d504bcfd8cba2b9bb31b8de18f900216d1cfeccf4443a40` | 91.207 |
| `gemma3-1b` | `django__django-12908` | `feeb7dfbdbbf39435d10eeead4d31cbfecf9a6687bfa3fc3101529196949e4b6` | 145.086 |
| `gemma2-2b` | `django__django-11179` | `7601ede11f411b23baec60603aac6f0338e85d382d46fc570e5a92c229b96596` | 134.216 |
| `gemma2-2b` | `django__django-11583` | `d2f7fd9d3e806268611504e299e43c046d9a9f30f3c77cbaa9f9b888bc9fefcf` | 491.533 |

### Frozen treatment of these records

- They remain in every scientific analysis denominator. No uncertainty score,
  decision, evidence/placebo branch, or protected outcome is removed.
- Their `wall_seconds` values are excluded only from descriptive
  single-worker latency and throughput summaries because the execution regime
  was deliberately different. They remain visible in the public artifact
  record and may be shown separately as the concurrency benchmark.
- No task is rerun to replace a scientific observation, and no protected label
  or outcome informed this decision.
- All subsequent formal model inference uses one continuously occupied MLX
  process. CPU-only evaluation, calibration, and analysis may execute in
  parallel only when doing so cannot alter actor inference.

This is a performance-measurement deviation, not a data exclusion. Primary
policy accuracy, causal uplift, recoveries, harms, CES references, learned
monitors, and controller selection are unaffected.
