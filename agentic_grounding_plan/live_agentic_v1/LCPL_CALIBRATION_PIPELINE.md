# LCPL FIT/DEV calibration and controller pipeline

Status: implemented and synthetically tested; no model run or TEST access is
performed by this code.

`lcpl_calibration.py` is the analysis boundary between formal paired LCPL
artifacts and a later TEST freeze. It accepts only sealed FIT/DEV artifacts and
has no TEST subcommand. It never loads or runs a language model.

## Exact analysis unit

Every output is bound to one:

- model, revision, weights, tokenizer/preflight/model receipts;
- runtime implementation and decoding configuration;
- decision-note score span and entropy convention;
- choice-logit pooling rule; and
- menu-construction stratum.

The production top-5 stratum and the explicitly gold-conditioned rank/type-
matched mechanism stratum are never pooled. Catalog, item, public menu, actor,
evaluation, diagnostics, and calibration receipts must all agree on the
stratum. The current sealed coverage is 64 FIT / 43 DEV for production top-5
and 90 FIT / 58 DEV for rank-matched. The 90-issue gate is not relaxed: the
production stratum is therefore underpowered/descriptive, while rank-matched
passes the issue-count gate only if all required artifacts for a controller
are scoreable.

## FIT calibration

The loader retains every frozen issue. An unscoreable generated note remains
in the denominator with reasons; it is not silently deleted.

Canonical CES uses one inclusive token ECDF for both summaries:

`CES = sqrt(F_R(mean(h)) * F_R(max(h)))`.

FIT issue scores exclude the entire scored issue from reference membership.
DEV uses the final full-FIT ECDF without refitting. Higher CES means a higher
entropy rank and thus greater uncertainty/hallucination suspicion; it is not a
probability of hallucination.

Three references are labeled separately:

- `CES-UNSUP`: all complete scoreable FIT note tokens, explicitly a
  contaminated approximation; gate 90 issues, 8 repositories, 3,000 tokens.
- `CES-FAITHFUL`: only an independently adjudicated, outcome-blinded faithful
  subset; gate 60 issues, 8 repositories, 2,000 tokens. It is unavailable when
  no valid blinded label artifact exists.
- `CES-ACTION`: scoreable notes with correct initial localization; gate 60
  issues, 8 repositories, 2,000 tokens. This outcome-conditioned,
  application-specific reference is never called faithfulness supervision.

CES scoreability is not a global gate. Core CES needs only the complete,
aligned native token-entropy trace. Missing expanded statistics such as
varentropy, Renyi-2 entropy, rank, or top-k mass do not invalidate CES or raw
entropy; they make only the dependent feature/controller unavailable. Likewise,
fixed-choice metrics remain independently scoreable when the generated note is
not. Every controller receives its own 90-issue/8-repository eligibility
receipt rather than inheriting a global all-features gate.

## Frozen logits battery

The pre-FIT metric registry is sealed into the FIT reference, value-model,
threshold-grid, and top-level receipts. New calibration bundles refuse to open
if the registry changes. The compact native trace schema
`lcpl-compact-native-logit-trace-v3-registry` supplies entropy, predictive
varentropy, Renyi-2 entropy, emitted-token NLL, top-one confidence/margin,
top-5/top-20 mass, rank, and token position without retaining full-vocabulary
vectors.

To contain multiplicity, the prespecified standalone trigger search is limited
to conceptually distinct scores:

- canonical CES-UNSUP/FAITHFUL/ACTION, when each reference passes its gate;
- raw token-entropy mean and maximum, and emitted-token mean NLL;
- normalized note-conditioned Choice-H and normalized note-free Choice-H;
- one minus the note-conditioned path-probability margin;
- five-rotation path-aligned Jensen--Shannon instability; and
- note-influence JS between the note-free and note-conditioned path
  distributions.

The note-free action score matters because a decision note explicitly names a
path: low post-note entropy can otherwise measure self-anchoring/copying rather
than well-grounded precommitment confidence. The note-influence features also
persist top-path flips and entropy/margin changes as diagnostics.

Richer summaries are retained primarily as diagnostics or inputs to the one
prespecified low-dimensional ridge monitor: entropy standard deviation and
late-minus-early trajectory, predictive-varentropy mean, Renyi-2 mean,
top-20 tail-mass mean, sequence length, note-free normalized Choice-H,
note-conditioned margin, rotation JS, and note-influence JS, alongside
canonical CES, entropy mean/max, and emitted-token mean NLL. The receipt
persists zero-variance and correlation diagnostics. Greedy emitted-token rank
is diagnostic only (normally rank one); emitted-token top-one probability is
not added beside its monotone NLL duplicate; and fixed-choice selected NLL is
not added beside its exact maximum-probability transform. Ridge regularization
is fixed at `alpha=1.0`; it is not tuned on DEV.

Evidence-minus-neutral changes in path entropy, confidence, margin, likelihood,
and distributional JS are recorded only as post-intervention mechanism
diagnostics. They cannot be inputs to the pre-retrieval controller because they
do not exist until after evidence retrieval.

The primary fitted value target is:

`real-evidence correctness - exact-token-matched neutral-placebo correctness`.

The secondary total-policy target is real evidence minus the initial
no-retrieval decision. Fixed-alpha ridge models are fitted for logit-only,
context-only, and context-plus-logit features with leave-one-repository-out
predictions. Standardization and coefficients use FIT only. A logit-based
claim is permitted only if context plus logits improves held-out primary-target
prediction over context alone. No `sklearn` dependency is used.

Each eligible controller receives at most six FIT-frozen threshold values at
the prespecified `.70, .75, .80, .85, .90, .95` empirical quantiles. The
deployed comparison is always strict `score > threshold`.

## DEV selection

If no FIT controller passes its own gate, the CLI writes a sealed stop receipt
before opening any DEV path. Otherwise DEV applies the frozen references,
models, and grids. It does not refit them.

A candidate must satisfy all of these issue-level constraints:

- at least 15 triggers and no more than 30% of DEV issues;
- at least 5 triggered issues whose initial decision was correct;
- empirical evidence-damage rate at most 0.10, where the denominator is those
  triggered initially-correct issues;
- accuracy no worse than initial no retrieval (`P0`);
- accuracy no worse than a deterministic budget-matched random evidence
  schedule; and
- accuracy no worse than the exact-token-matched neutral-placebo policy on the
  same triggers.

Harm and recovery counts are persisted. The exact one-sided 95% binomial harm
upper bound is descriptive; it does not certify a population harm rate from
small DEV. Accuracy is the selection endpoint. Evidence characters, prompt
tokens, and branch-latency availability are reported separately; no undefined
utility-cost coefficient is introduced.

If several rules are admissible, selection is deterministic: constrained
accuracy, then real-minus-placebo effect, then real-minus-initial effect, then
fewer triggers, then controller ID/threshold. A context-only winner is retained
as such; the code does not force a logit or CES result. If no rule is
admissible, the correct result is a stop before TEST.

DEV also freezes two maps for every prespecified controller, so comparative
TEST results require no TEST-side threshold selection:

- `best_admissible_by_controller` (also exposed as
  `selected_by_controller`) contains the best threshold satisfying every guard,
  or an explicit unavailability receipt; and
- `best_budget_feasible_diagnostic_by_controller` contains the best threshold
  satisfying the trigger-count/rate budget even if it failed a harm or
  noninferiority guard. These are always labeled non-deployable and secondary.

Thus CES-UNSUP, raw entropy/NLL, note-conditioned and note-free Choice-H,
margin/rotation/note-influence signals, context-only, logit-only, and
context-plus-logit comparisons can be applied unchanged on a later authorized
TEST split whenever their FIT/DEV gates produced a receipt.

## Sealed outputs

FIT writes four append-safe receipts:

- `ces_references.json`;
- `value_models.json`;
- `threshold_grids.json`; and
- `fit_calibration_receipt.json`.

DEV writes `dev_controller_selection.json`, either a controller candidate for
a separate TEST freeze or a stop receipt. All input artifact/file hashes,
membership, scoreability failures, folds, coefficients, grids, candidates,
costs, harm counts, and gates are retained.

The diagnostic-only FIT stability pass writes one separately sealed
`fit_stability.json` beside the model's FIT/DEV directories. It never modifies
the four calibration receipts, never opens DEV or TEST, and cannot affect
controller selection. It quantifies CES-reference, frozen-threshold, and
fixed-ridge refit stability under the prespecified repository-stratified
subsamples in `protocols/CALIBRATION_STABILITY_PLAN.md`.

## Commands

Use a separate catalog/root/output directory for each stratum.

```bash
python agentic_grounding_plan/live_agentic_v1/lcpl_calibration.py fit \
  --catalog PATH --actor-root PATH --evaluation-root PATH \
  --diagnostics-root PATH --model MODEL_KEY \
  --stratum MENU_CONSTRUCTION_STRING --output-dir PATH
```

An optional `--faithfulness-labels PATH` is accepted only when its sealed
blinding/regime contract passes.

After FIT calibration, run its prespecified stability analysis:

```bash
python -m agentic_grounding_plan.live_agentic_v1.calibration.stability \
  --catalog PATH --actor-root PATH --evaluation-root PATH \
  --diagnostics-root PATH --model MODEL_KEY \
  --stratum MENU_CONSTRUCTION_STRING --fit-dir PATH \
  --output PATH/fit_stability.json
```

`scripts/run_fit_dev.py` performs this step automatically between FIT
calibration and DEV generation. A process that was already running before this
step was added must execute the command once from its completed FIT bundle; it
must not rerun or overwrite actor inference.

```bash
python agentic_grounding_plan/live_agentic_v1/lcpl_calibration.py dev \
  --fit-dir PATH --catalog PATH --actor-root PATH \
  --evaluation-root PATH --diagnostics-root PATH --output-dir PATH
```

The synthetic suite is `test_lcpl_calibration.py`; it covers inclusive/LOO
CES, leakage and TEST denial, strict stratum separation, controller-specific
scoreability, missing-expanded-field isolation, note-free Choice-H and
note-influence JS, grouped folds, gate boundaries, deterministic
thresholds/random baselines, the 10% damage boundary, per-controller freezes,
and fail-closed selection. Its end-to-end case constructs sealed
90-FIT/58-DEV catalogs, menus, compact-v3 token traces, five-rotation note-free
and note-conditioned choices, diagnostics, actors, and evaluations, then
writes/opens every FIT receipt and selects DEV without model inference.

Run FIT and DEV separately for each of the five frozen model keys:
`gemma2-2b`, `gemma3-1b`, `gemma3-4b`, `ministral3-3b`, and `mistral7b`.
Each model must use its own output directory; a reference or model receipt from
one key cannot be opened under another key. From the project root, the frozen
rank-matched catalog is
`agentic_grounding_plan/live_agentic_v1/manifests/lcpl_fit_dev_rank_matched_catalog_v1.json`
(artifact
`41f0903ad15245a8055533453e57dc8510f4ebe4bda78f73c35a2c67dda79d15`).
