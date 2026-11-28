# Live canonical-file decision benchmark

<!-- Canonical action-menu construction protocol. -->

## Purpose and claim boundary

This benchmark asks a narrower question than full SWE-bench repair: **can a
native-logit monitor identify a live software-agent decision whose canonical
patch-file localization improves after one bounded repository fact?** It is
designed for 1--7B local models that often cannot complete an entire repair.

The endpoint is whether the final A--E choice names a file modified by the
canonical SWE-bench patch. This is a reproducible proxy for next-action
usefulness. It is not an oracle for the universally best next inspection, and
it is not an end-to-end repair-success claim. Full protected repair evaluation
remains an external validation tier.

## Frozen item construction

Item construction occurs before model inference in two ordered stages.

1. Using only the public issue and pristine pinned repository, the frozen
   retriever first removes paths classified as tests by its fixed public path
   rule, then lexically ranks production source paths and selects its top five.
2. Those five paths are permuted by a task hash. The label/path set and a
   symmetric per-candidate diagnostic table are sealed before the patch is
   opened.
3. The diagnostic table contains rank, score, matched-term count, frozen
   production/test role, suffix, depth bucket, and size bucket for every
   candidate. It contains no gold marker and is withheld from the actor and
   controller until inference is sealed, when it supports path-only artifact
   baselines.
4. Only then does the private builder read the patch. An item is eligible if
   and only if exactly one modified source path is already in the public-only
   top five. Gold is never inserted and no candidate is replaced.
5. The eligible menu publishes only `label` and `path`, plus the diagnostic
   artifact commitment. The correct path/label and other patch paths remain in
   a mode-0600 receipt below a mode-0700 tree.

Zero- and multiple-gold top-five sets are recorded as pre-model coverage
failures. Coverage and exclusions are reported by split, repository, and
single- versus multi-file patch. There is no post-model task filtering. Formal
TEST menus must not be built or opened until the study is frozen.

The sealed pre-model coverage audit found 64/100 FIT and 43/60 DEV items with
exactly one gold source path in this production-only public top five. This is
the primary, outcome-blind construction and remains the cleanest estimand, but
64 FIT items cannot satisfy the prespecified 90-item value-fitting gate.

Accordingly, a **separate controlled rank-matched stratum** is permitted. It is
explicitly gold-conditioned and is never described as outcome-blind: after a
complete public production-file ranking is frozen, it requires a unique gold
file at rank at most 50 and at least 12 non-gold files matching role, suffix,
and depth bucket exactly. The 12 nearest rank/score matches form the fixed
pool; four paths and all five label positions are selected using distinct
evaluator-private, precommitted salts. The actor still receives only five
label/path pairs, and symmetric diagnostics still contain no gold marker. Its
pre-model audit covers 90/100 FIT and 58/60 DEV items; all 12 exclusions are
gold ranks above 50, and no item fails the exact-stratum pool gate. Results
from this powered controlled stratum and the outcome-blind top-five stratum
must be reported separately and must never be pooled.

## Live decision sequence

For packet arms, the model first emits exactly one sentence of at most 35 words
under a 128-token hard cap. No shell grammar is imposed. Its native,
full-vocabulary per-token entropy and selected-token NLL trace are retained.
Length-truncated, empty, unaligned, or nonfinite traces are marked unavailable
for CES reference construction rather than silently included. Sentence-count,
line, and word-limit violations remain visible elicitation diagnostics but do
not by themselves exclude an otherwise complete native-logit trace.

The decision prompt is scored against exact one-token completions A--E; the
label is not sampled from free text. Raw A--E logits are diagnostic because a
model may have a strong fixed letter prior. The primary action distribution is
therefore combined across a fixed balanced set of five cyclic label-to-path
permutations. Each path occupies every label once; normalized
log-probabilities are mapped back to paths, averaged, and softmax-normalized.
Arithmetic probability averages remain diagnostic only. This outcome-free
control cancels additive label-token bias without erasing an additive semantic
path score.

If retrieval is selected, the harness inspects the initially chosen file. A
deterministic public-term-centered line window is read from the live pinned
source, returned verbatim, and followed by one fixed reconsideration note and
one new A--E score. The model never writes a shell command. The evidence reader
has no write API, reads one safe relative file, and verifies that file's hash
before and after. Repositories are not copied per arm or model.

The private evaluator runs only after the actor artifact is sealed. It verifies
the exact public-menu hash and private canonical label membership, and then
reports initial/final localization correctness and probability mass on the
canonical action without publishing the gold path.

## Experimental arms

- `N0`: label scoring with no generated decision note and no retrieval. This
  is the no-guidance baseline.
- `P0`: decision note and A--E scoring, with no retrieval.
- `P_PLACEBO`: the same second note and second A--E scoring calls as an
  intervention, but explicitly no repository evidence. This separates evidence
  value from a second inference pass.
- `P_ALWAYS`: inspect the initially selected file, then reconsider.
- `P_TRIGGER`: retrieve only when a FIT-calibrated, DEV-frozen monitor strictly
  crosses its threshold.
- `P_RANDOM`: a deterministic task/model/seed hash selects retrieval at the
  DEV-frozen, budget-matched rate.

Formal paired comparisons must generate the initial note and A--E distribution
once, seal that prefix, and fork all post-prefix arms from it. The current
engineering-smoke CLI runs arms separately and records a deterministic semantic
prefix hash; those smoke outputs are explicitly `formal_evidence_eligible=false`
and must not be promoted to paper evidence. A batched prefix-fork runner is a
formal-run prerequisite.

## Logit metrics and calibration

The benchmark retains two complementary logit views.

1. **Decision-aligned logits:** entropy, maximum probability, margin, and NLL
   over the five executable A--E actions.
2. **Free-note token logits:** the full-vocabulary entropy/NLL trace, note
   length, mean, maximum, and upper quantiles.

Canonical CES is computed only after a per-model FIT reference ECDF is frozen.
`CES-UNSUP` uses all complete FIT note tokens and is always labeled as a
contaminated unsupervised reference. Initial localization correctness may be
used to define a target-conditioned diagnostic named `CES-CORRECT`; it must not
be called `CES-SUP`. `CES-SUP` is available only if independent adjudicators
label enough note packets as factually faithful without using localization or
repair outcome as a proxy.

For each model, FIT constructs CES references and fits candidate uplift/value
monitors. DEV selects the metric, threshold, intervention budget, and harm
guard. Only then may the controller be evaluated on locked TEST. Comparisons
include CES variants, action entropy/margin, note mean/max/p90 entropy,
selected-token NLL, length, and fitted combinations. The paper must report the
best prespecified native-logit method even when it is not CES.

## Current engineering-smoke status

The earlier two gold-injected smoke menus for `django__django-16408` and
`sympy__sympy-22714` are engineering history only and are incompatible with
the v2 outcome-blind menu schema. Fresh v2 menus must pass the pre-model top-five
coverage gate. No earlier smoke outcome is calibration or efficacy evidence.

The sealed aggregate coverage receipts are
`manifests/lcpl_menu_coverage_audit_v3_production.json` and
`manifests/lcpl_rank_matched_coverage_audit_v1.json`. Their task-level rows are
private and neither audit writes a formal menu or observes model output.
