# LCPL/CES code audit — 2026-11-22

## Verdict

**The current `lcpl_rank_matched_v4_modular` FIT collection should continue.**
This audit found no defect that invalidates the native-logit traces, per-model
FIT data, real-evidence branch, token-matched placebo branch, protected labels,
or source-tree receipts being collected now. There is no stop-or-rerun trigger.

The active collection regime was revalidated against
`freezes/lcpl_rank_matched_v4_modular_fit_dev.json`; its seal remains
`c7a35af16142e5cebecc221321dfce583e886cc41ce47517424d8ce4d69b9af1`.
After the downstream corrections described below, the supported test
entrypoint completed **201 tests successfully**:

```text
agentic_grounding_plan/pilot/.venv/bin/python -m unittest discover -q \
  agentic_grounding_plan/live_agentic_v1

Ran 201 tests in 11.082s
OK
```

The ordinary pytest entrypoint now also completes successfully:

```text
agentic_grounding_plan/pilot/.venv/bin/python -m pytest -q \
  agentic_grounding_plan/live_agentic_v1/tests

201 passed, 38 subtests passed in 12.04s
```

No actor count, partial outcome, or live-run result was inspected during this
bounded audit.

## Data-validity checks that passed

### 1. Native logits and token alignment

- `models/mlx_adapter.py` captures the full-vocabulary model logits through an
  identity MLX-LM logits processor before temperature sampling or truncation.
  Returning the original tensor leaves generation unchanged.
- Metrics are normalized in float32 from that captured vector. The emitted
  token is explicitly aligned with its corresponding capture index; missing,
  duplicated, or shifted captures fail closed.
- The trace records entropy, varentropy, Renyi-2 entropy, selected-token NLL
  and pessimistic rank, top-1/top-2 confidence and margins, and top-5/top-20
  mass. Full vocabulary vectors are not persisted.
- The adapter compares captured logits with MLX-LM's streamed distribution on
  the same cached path and preflights cache/no-cache identity, contextual A--E
  tokenization, prompt masking, and note scoreability for every pinned model.
- Local model identity, revisions, quantization, checkpoint hashes, tokenizer
  policy, adapter source hash, and preflight receipt are bound to artifacts.

**Conclusion:** FIT entropy/logit traces are genuine same-pass model outputs,
not llama.cpp approximations, sampler-only scores, or reconstructed logits.

### 2. CES implementation and calibration separation

- Canonical CES is implemented as
  `sqrt(F_R(mean(H_t)) * F_R(max(H_t)))` using one shared, inclusive token ECDF.
- The reference is a length-weighted pool of all admitted non-EOS token
  entropies, matching the source CES construction. FIT scoring removes the
  entire issue from its own reference; DEV and TEST use the full frozen FIT
  reference.
- References are bound separately to model, execution regime, benchmark
  stratum, and FIT membership. FIT, DEV, and TEST artifacts cannot be mixed.
- CES-UNSUP uses all scoreable FIT notes. CES-ACTION is clearly labeled as an
  outcome-conditioned ablation. CES-FAITHFUL is accepted only with a sealed,
  independently adjudicated FIT label artifact blinded to localization and
  evidence outcomes.
- Threshold candidates are fixed FIT quantiles and use one strict convention,
  `score > threshold`. FIT outcomes do not choose scalar thresholds. DEV alone
  selects from the frozen grid under trigger-budget, harm, and noninferiority
  guards; TEST cannot refit anything.
- The ridge value monitors use fold-local standardization for grouped
  leave-one-repository-out predictions, a fixed alpha of 1.0, and final
  full-FIT coefficients only after the feature set and alpha are frozen.

**Conclusion:** the per-model FIT calibration logic is correct for the stated
held-out protocol and is stricter than the original paper's in-sample
evaluation. FIT examples are not evaluation examples.

### 3. Live intervention and matched control

- The actor first generates a label-free decision note and scores five real
  candidate-file actions under all five cyclic A--E mappings. Log-linear
  pooling cancels additive label-token priors while retaining path evidence.
- The intervention reads a bounded, public-term-centered window from the
  initially selected repository file through a fixed read-only executor. It
  does not execute a model-produced shell command.
- Real evidence is compared with a sealed neutral replacement of exactly the
  differing prompt-token span. Total prompt length and completion-boundary
  suffix are identical, contextual A--E completions remain exact one-token
  choices, and every receipt is hash-bound.
- The source tree is hashed before and after each episode. A mutation, symlink
  traversal, private label in actor data, or runtime-source change aborts the
  episode.

**Conclusion:** FIT collects a real closed-loop inspect-and-revise potential
outcome, not a detached hallucination score or a toy string substitution.

### 4. Locked TEST causal ordering

- `runtime/locked_test_runner.py` has no fitting path. It seals the initial
  state, scores only frozen FIT controllers, and seals the online retrieve/no-
  retrieve action before opening repository evidence.
- The deployed action cannot use TEST labels or outcomes. Universal real and
  placebo branches are generated only after the online action is immutable and
  never feed back into that action.
- `evaluation/locked_test.py` opens the canonical private path only after the
  actor run and action receipts are sealed. It reconstructs all frozen policies
  from the same initial/placebo/evidence outcomes.
- `analysis/locked_test.py` requires the complete common TEST denominator for
  all five models, uses a shared repository-stratified bootstrap, includes
  leave-one-repository-out and McNemar sensitivity analyses, and applies a
  simultaneous max-|t| family adjustment to prespecified scalar-logit claims.

**Conclusion:** the planned TEST run is genuinely online at the intervention
decision, while its counterfactual policy comparisons remain post-action
shadows. TEST-side controller or threshold selection is blocked.

### 5. Orchestration and freeze boundaries

- `scripts/run_fit_dev.py` executes models sequentially on the 16 GB Apple
  unified-memory system and deliberately has no TEST command.
- It performs FIT actor collection, protected FIT evaluation, per-model FIT
  calibration, sealed FIT-only stability diagnostics, then DEV
  actor/evaluation/selection only when the FIT gate passes. CES diagnostic
  unavailability does not suppress independently eligible choice-logit
  controllers.
- The later study freeze requires all five model-specific FIT/DEV receipts,
  freezes every comparator and the selected controller, binds the locked TEST
  plan by hash without parsing it, and hashes the TEST runtime/evaluator/
  analysis implementation.
- `scripts/run_locked_test_study.py` now provides one explicit-authorization
  all-model execution path: create and re-verify the one-way freeze, construct
  the actor-safe catalog, run each model in a separate process, evaluate the
  complete denominator, analyze once, and render the reporting bundle. The
  orchestrator itself is included in the frozen TEST runtime hashes.
- Existing concurrency-affected episodes are documented as latency-only
  deviations; their scientific decisions and native logits remain valid.

## Required downstream work — does not invalidate FIT

### A. Calibration-stability diagnostics added; execution awaits complete FIT

The protocol promises calibration-size, reference, threshold, and coefficient
stability analyses. These are now implemented in `calibration/stability.py`
under the prespecified `protocols/CALIBRATION_STABILITY_PLAN.md`: 200
repository-stratified whole-issue subsamples at each available non-full size,
with CES token-ECDF/LOO-score stability, every frozen controller's threshold
stability, and alpha-1 ridge coefficient/prediction stability. The artifact is
sealed, accepts FIT only, records that DEV/TEST were not accessed, and cannot
modify deployment artifacts.

Execution correctly remains pending until each model has a complete sealed FIT
calibration bundle. This is a **required diagnostic analysis**, not a raw-data
defect, and it must not be used post hoc to change a controller family or TEST
threshold.

### B. Preserve the strict FIT gate; do not relax it after observing data

CES-UNSUP and the value monitor require 90 scoreable FIT issues across eight
repositories; the unsupervised reference also requires 3,000 tokens. Because
the rank-matched FIT set has 90 issues, one unscoreable note makes those
particular controllers unavailable. Choice-space scalar controllers can still
remain available.

This fail-closed behavior is intentional and tested. If it fires, the valid
result is “controller unavailable under the preregistered gate,” not a silent
gate relaxation. A changed gate would require a new, clearly versioned study.

### C. True note-free baseline added to locked analysis

The current primary `no_guidance` baseline is actually **no retrieval with the
same generated structured decision note**. This is the right counterfactual
for measuring the uplift from an entropy-triggered evidence action, but the
name can be misunderstood as “no prompt/note guidance.”

Every episode already stores and the protected evaluator already scores
`menu_only_no_note`. The locked analysis now reports both:

1. no retrieval, same structured note (`I`), the primary policy baseline; and
2. menu-only/no generated note, a structure-and-rationale ablation.

It also reports the paired structured-note-minus-menu-only contrast at each
model and macro level. This required no new model run and was completed before
the one-way TEST study freeze, because `analysis/locked_test.py` becomes part
of that freeze.

### D. Headline heatmap completeness corrected

`analysis/reporting.py` now includes all prespecified admissible standalone and
learned controllers in the metric heatmap: the CES variants, entropy mean/max,
selected-token NLL, choice entropy with and without the note, one-minus choice
margin, rotation JS, note-influence JS, and the three value models. Its caption
now states the actual scope. This was a reporting issue only; no scientific raw
artifact changed.

### E. Treat CES-FAITHFUL availability honestly

The current orchestrator does not provide an independent faithfulness-label
artifact, so CES-FAITHFUL will correctly be unavailable. CES-UNSUP and the
separately named correct-action-conditioned ablation remain available if their
gates pass.

A source-style faithful-reference experiment would require independent blinded
adjudication bound to the actor artifacts and a new immutable calibration
output directory. Initial-action correctness must not be renamed “faithful.”
No model inference needs to be repeated, but a post hoc proxy must not be used.

## Claim and terminology boundaries for the paper

- LCPL is a real one-step agentic loop—decide, optionally inspect, revise—but
  it is not full SWE-bench repair. The primary endpoint is canonical patch-file
  localization among five plausible production files.
- The rank-matched primary stratum is explicitly gold-conditioned: the gold
  file is guaranteed to be present and distractors are type/rank matched. It
  isolates the value-of-information mechanism but does not establish open-
  world retrieval performance.
- The natural public-top-5 stratum is a descriptive robustness tier and is not
  powered for the same 90-issue calibration gate.
- CES is a rank score, not a calibrated probability of hallucination or of
  intervention benefit. A policy contribution exists only if a frozen
  logit-based score improves TEST decisions over no retrieval, placebo,
  budget-matched random retrieval, and context-only controls.
- The “universal evaluator shadow” is more precisely post-action shadow actor
  inference followed by protected evaluation. It is causally isolated, but it
  should not be described as if no model inference occurred.

## Reproducibility hardening

These issues do not affect the current scientific artifacts:

1. The common FIT/DEV freeze is valid and actor artifacts bind their own source
   hashes, but `scripts/run_fit_dev.py` does not itself re-check the common
   freeze before launching each model. A future-generation orchestrator should
   make that check explicit. Do not change frozen actor code during v4.
2. The two legacy relative imports have been normalized. Both ordinary
   `pytest` collection (201 tests plus 38 subtests) and the documented
   package-level `unittest discover` command (201 tests) now pass.
3. `environment/runtime.json` now records `validated_test_count: 201`, matching
   the current supported suite, without changing the locked actor runtime.
4. Paper-ready TikZ fragments have deterministic synthetic tests, but final
   figures must still be compiled inside `ces_agentic_study.tex` and visually
   checked after real sealed TEST results exist.
5. The standalone pre-results manuscript now compiles to a 10-page PDF with
   zero LaTeX warnings or bad boxes and has passed an all-page visual and text-
   extraction check. Exact source/PDF hashes and the explicit no-results
   boundary are recorded in
   `paper_outputs/pre_results_build_receipt.json`. This verifies the reporting
   shell only; it does not authorize numerical claims before sealed TEST.

## Decision

Continue the existing FIT collection unchanged. After each model's raw FIT
completion, execute its sealed calibration and FIT-only stability analysis;
then use DEV for the prespecified controller selection. The note-free baseline
and complete reporting corrections are already implemented and tested. Do not
alter or overwrite the active v4 actor outputs, and do not open TEST until the
all-model FIT/DEV freeze and final locked analysis code are complete.
