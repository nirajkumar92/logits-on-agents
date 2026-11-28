# Calibration protocol for live native-logit control

<!-- Canonical per-model FIT/DEV calibration protocol. -->

Status: engineering protocol; no TEST access authorized.  This file separates
model-score calibration from policy-threshold calibration.  Neither may use the
completed detached-report study.

The full-repair regime scores the structured evidence/expected-effect span.
The LCPL amendment in `LCPL_PROTOCOL.md` instead scores the complete fixed
pre-choice decision note and uses permutation-balanced path-choice logits.
These are different calibration regimes: neither reference, feature transform,
nor threshold transfers between them.

## 1. Unit of calibration

Every calibration artifact is bound to one exact regime:

- model repository, revision, and local weight hashes;
- quantization, MLX and MLX-LM versions;
- tokenizer files and tokenizer-load policy (including the Mistral regex fix);
- declared and effective stop-token IDs;
- chat-template hash and any recorded role transformation;
- structured-packet prompt and score-span definition;
- decoding and native-logit convention.

A reference or threshold from one model is never applied to another model.
Changing any item above creates a new calibration regime.

## 2. What must run before calibration

Only two kinds of live run precede calibration:

1. **Engineering smoke**, on previously used tasks that are barred from formal
   evidence, checks parsing, sandbox execution, stop behavior, and model
   competence.
2. **FIT collection**, on fresh FIT issues in the exact structured `P0`
   regime, supplies the decision states and logits that are calibrated.

No uncertainty-triggered DEV or TEST trajectory may run before the relevant
per-model FIT artifacts exist.  FIT checkpoints for paired no-check/check
continuations are sampled by a frozen outcome-blind hash, never by looking at
their uncertainty or eventual utility.

## 3. Native statistics extracted at every decision

For every emitted non-EOS token, retain the selected token, native raw-logit
source dtype, full-vocabulary entropy in nats, selected-token log probability,
top-one/top-two probabilities and margins, and raw-versus-stream numerical
diagnostics.  The primary fixed span is the union of the value tokens in
`EVIDENCE_BASIS` and `EXPECTED_EFFECT`; labels, bash, and boilerplate are
excluded. Empty, malformed, or unalignable spans are recorded as unscoreable
and never silently removed from denominators. Reaching the fixed generation
ceiling is recorded separately as right-censoring. As in the source CES
experiments, it does not invalidate an otherwise aligned, finite trace with at
least two non-EOS tokens; the calibration layer revalidates such traces rather
than relying on the older producer-side truncation flag.

Entropy is computed by promoting the unmodified same-pass logits to float32 and
renormalizing before sampling temperature or truncation.  Greedy decoding does
not turn the predictive distribution into a point mass.

## 4. Canonical CES references

For a model, let `R` be a sorted FIT pool of reference-token entropies and let
`F_R(x) = count(r <= x) / |R|` use inclusive ties.  For a new decision span
with token entropies `h_1,...,h_m`, canonical CES is

`CES = sqrt(F_R(mean_i h_i) * F_R(max_i h_i))`.

The same token ECDF transforms both the span mean and maximum.  We do not fit
separate mean/max CDFs and call the result canonical CES.

Two references are prespecified:

- **CES-SUP:** only FIT packets independently adjudicated as fully faithful to
  the information available before the action.  Task success is not a proxy
  for factual faithfulness.  If the frozen minimum independent-task,
  repository, faithful-packet, or token counts are unmet, CES-SUP is reported
  unavailable.
- **CES-UNSUP:** all valid scoreable FIT packet tokens, including finite
  length-limited traces, explicitly treated
  as a contaminated approximation rather than a faithful reference.

Reference membership, token values, ties, saturation, task/repository counts,
and hashes are persisted.  Reference-size subsampling is by whole issue, not by
token.  Canonical CES remains length-unstratified; length-stratified scores are
diagnostic variants and cannot silently replace it.

## 5. Fitting intervention value

FIT also contains paired continuations from the identical pre-action
filesystem, transcript, proposal, and phase-keyed seed schedule:

`Delta U = U(fixed evidence check) - U(no check)`.

The logit-only value monitor is fitted from prespecified logit features using
issue-grouped out-of-fold predictions and regularization.  All standardization,
imputation, coefficient selection, and feature availability decisions use FIT
only.  A context-only model and a context-plus-logit model use the same folds.
The paper may call the selected controller logit-based only if logit features
add held-out value beyond the context-only control.

## 6. DEV policy calibration

DEV does not refit the CES ECDF or value-model coefficients.  It selects, from
a frozen grid:

- one candidate score/controller;
- a strict `score > threshold` rule;
- at most one intervention per episode and a maximum intervention rate;
- the first-crossing timing rule;
- the frozen opportunity scope (primary all-decision fact acquisition versus
  the prespecified `EDIT`/`FINISH` risk-gating ablation);
- empirical damage and cost constraints;
- a budget-matched random schedule.

Thresholds are chosen on issue-level outcomes.  Repeated turns and tokens do
not increase the independent sample size.  Threshold and candidate stability
are bootstrapped by issue and checked leave-one-repository-out.  A small DEV
sample can impose an empirical harm constraint but cannot certify a population
harm probability; its one-sided upper bound is reported.  If no admissible and
stable rule exists, the correct DEV result is to stop before TEST.

## 7. Freeze and TEST

Before TEST, one machine-readable receipt seals model artifacts, prompts,
parsers, score spans, FIT references, monitor coefficients, thresholds,
intervention budget, evaluator receipts, task manifest, utility, and analysis
code.  TEST applies those artifacts without reference refitting, threshold
changes, prompt repair, metric substitution, or outcome-driven reserve use.

## 8. Required calibration receipts

For each model, formal execution requires:

1. native-logit/stop/cache preflight receipt;
2. FIT membership and checkpoint-sampling receipt;
3. CES-SUP and CES-UNSUP reference bundles, including unavailability reasons;
4. issue-grouped monitor-fit and out-of-fold-prediction receipt;
5. DEV threshold/harm/budget/stability receipt;
6. final TEST freeze receipt.

Calibration makes a score comparable to its own fitted regime.  It does not by
itself make CES a probability of hallucination, prove false-positive control,
or show that an intervention helps.  Those are separate held-out questions.
