# Live Canonical-Patch Localization protocol

<!-- Frozen study protocol; canonical location: protocols/. -->

Status: **engineering amendment; no formal model outcomes collected; TEST locked**
Protocol family: `live-logit-control-v1-lcpl`
Primary role: decision-level mechanism benchmark for small local models

## 1. Question and scope

The benchmark asks a deliberately narrower question than full software repair:

> Given a public issue and five plausible files in its real pinned repository,
> can a controller derived from the actor's native logits decide when one
> bounded inspection of the actor's proposed file improves localization of a
> canonical file modified by the gold patch?

This is a live agent decision: the actor proposes a repository action, the
controller acts before that proposal is committed, a selected-file inspection
reads the actual repository, and the actor makes the decision again. The
endpoint is nevertheless **canonical patch-file localization**, not general
next-action utility, patch correctness, or end-to-end issue resolution. Those
broader claims require the separate full-repair harness.

## 2. Item construction and privacy boundary

Items are constructed before model inference from the outcome-blind allocation.
The fixed retriever first removes paths classified as tests by its frozen
public path rule, then lexically ranks production source paths using only the
public issue and pristine base repository. Its top five are hash-permuted and sealed before
the private patch is opened. A symmetric actor-withheld diagnostic artifact
records each candidate's public rank, score, matched-term count,
production/test role, suffix, depth bucket, and size bucket without a gold
marker. Its commitment is published with the menu.

Only after this public-only first stage does the evaluator read the patch. An
item is eligible exactly when one modified source path is already present in
the frozen top five. Gold is never injected, and candidates are never replaced
after the coverage check. Zero- or multiple-gold menus are sealed as pre-model
coverage failures. The actor sees only the issue and five label/path pairs;
the canonical label, patch, hidden tests, and diagnostics table remain outside
the actor/controller boundary until inference is sealed. The evaluator checks
the exact public-menu and diagnostics commitments against the private receipt.

Coverage and exclusions are reported by split, repository, and patch
multiplicity. Because a gold-modified file need not be the only reasonable
file to inspect, the paper must retain the canonical patch-file localization
endpoint name. Single-gold items carry the primary claim; multi-file items are
a prespecified secondary stratum even when exactly one path enters the top five.

A second, explicitly gold-conditioned **rank-matched** mechanism stratum is
materialized in different public-menu, private-label, catalog, run, and
evaluation roots. It requires one production gold file within public lexical
rank 50 and at least twelve non-gold production files matching its role,
suffix, and depth bucket exactly; four distractors and the five label positions
are selected with separately committed evaluator-private salts. Its catalog
and every run bind the rank-matched construction identifier. It is reported
separately and is never pooled with the outcome-blind primary top-five stratum.

The frozen production-only coverage audit yields 64/100 FIT and 43/60 DEV
eligible outcome-blind top-five items. This is the primary high-integrity
construction, but it is not large enough for the 90-FIT-item value-fitting
gate below. It therefore cannot silently be enlarged by injecting gold.

A second, explicitly gold-conditioned controlled stratum is constructed and
analyzed separately. The public production-file ranking is frozen first. The
item must have exactly one production gold file at rank at most 50 and at
least 12 non-gold files matching the gold file's role, suffix, and depth bucket
exactly. The nearest 12 by log-rank and lexical-score distance form the pool;
four distractors are selected with an evaluator-private precommitted salt, and
the five label positions use a different precommitted salt. Only commitments
are public. The same symmetric actor-withheld candidate diagnostics are kept
without a gold marker. The pre-model audit yields 90/100 FIT and 58/60 DEV
items; the 12 exclusions all exceed the frozen rank cap, while every exact
stratum has at least 15 non-gold paths. This powered controlled-choice stratum
does not estimate natural retriever coverage. It and the outcome-blind
top-five stratum are never pooled.

## 3. Identical pre-intervention decision

For each task and model, the primary structured regime first generates exactly
one short sentence (at most 35 words) from the public issue and menu, with a
128-token safety cap and fixed phase seed. Length-capped, empty, unaligned, or
nonfinite native-logit traces are unscoreable rather than treated as complete.
Sentence-count, line, and word-limit compliance are retained as elicitation
diagnostics, but style noncompliance alone does not exclude an otherwise
complete trace from the CES reference. The note has no shell syntax. All
non-EOS note tokens retain same-pass full-vocabulary entropy, varentropy,
Rényi-2 entropy, selected-token log probability and pessimistic rank, top-one
probability, top-two margin, top-5/top-20 mass, vocabulary size, token
position/ID, model/template provenance, and numerical diagnostics. These are
compact scalars from the same native forward pass; full-vocabulary vectors and
additive-shift-sensitive raw energy are not persisted. Canonical CES eligibility
depends on its complete aligned entropy trace, while each expanded statistic
has feature-specific availability and cannot make an otherwise valid CES trace
disappear.

The actor then chooses among `A`--`E` by exact cached completion scoring. Each
label must be one context-preserving token for that model. Raw single-mapping
scores are retained only as a diagnostic because small models can have extreme
letter-token priors unrelated to the repository choice. The primary decision
uses five frozen cyclic label/path mappings, so every candidate occupies every
label exactly once. Normalized log-probabilities are mapped back to paths and
averaged, then a softmax produces the primary path distribution. This
equal-weight logarithmic pool exactly cancels an additive fixed label-token
bias while preserving an additive semantic path score. Arithmetic probability
averages are diagnostic only because a dominant label prior can flatten them.
This balanced score is called
**conditional choice entropy (`Choice-H`)**; it is not full-vocabulary entropy
and not a probability that the decision is correct.

The initial note, prompt bytes, menu, source hash, choice scores, and phase-seed
schedule are saved once. Every paired continuation reuses this byte-identical
prefix; separate arm reruns are not accepted as paired evidence.

## 4. Fixed evidence contrast

The proposed path identifies one candidate file. The evidence intervention
executes a deterministic read-only excerpt centered on public-issue terms in
that file and returns the raw bounded repository text. The primary contrast
then rescores the same five candidate choices directly; it does **not** insert
a generated reconsideration note between evidence and choice.

For each cyclic label/path mapping, the adapter renders both the real-evidence
choice prompt and the corresponding empty-evidence prompt with the model's
actual chat template. Their longest common token prefix and suffix identify
the evidence-differing span. In the placebo prompt, that real span is replaced
one-for-one by a preflighted cycle of nonspecial neutral tokens. The adapter
requires the real and placebo prompts to have exactly the same input-token
count and completion-boundary suffix, verifies that the filler decodes to no
issue or candidate string, and scores only contextually exact one-token
`A`--`E` completions. Sealed artifacts retain prompt hashes, counts, and the
compact intervention receipt, never the full prompt-token sequence.

Three potential outcomes are collected from the identical initial prefix
during FIT:

1. **No retrieval:** retain the initial decision.
2. **Token-neutral placebo:** rescore after the exact-length neutral replacement.
3. **Evidence:** rescore after the real selected-file excerpt.

Evidence minus token-neutral placebo is the primary information contrast.
Generating same-seed reconsideration notes after a character-layout-preserving
lexical mask versus real evidence is retained only as a realism diagnostic;
its actual prompt-token counts and ratio are reported, and it is not described
as compute matched. No branch may synthesize a shell command, receive gold
localization, or inspect a different file selected with private knowledge.

## 5. Candidate logit methods

Pre-intervention candidates are fixed before DEV:

- `Choice-H`, maximum candidate probability, top-two candidate margin, and
  selected-candidate negative log probability;
- the finite note/action metric set and formulas frozen in
  `LOGIT_METRIC_REGISTRY.md`, including entropy, selected surprisal,
  confidence/gap, varentropy, selected rank/tail mass, rotation instability,
  and menu-only/no-note versus note-conditioned Choice-H;
- canonical `CES-UNSUP`, using all complete initial FIT note tokens in one
  inclusive token ECDF per model/regime;
- canonical `CES-FAITHFUL`, using only independently adjudicated factually
  faithful initial FIT notes;
- optional `CES-ACTION`, whose reference uses correct-localization notes and is
  explicitly application-specific rather than canonical supervised CES;
- `LVI-logit`, an issue-grouped FIT value monitor using only logit features;
- `CONTEXT`, a non-logit control using prespecified public task/menu features;
- `CONTEXT+logit`, testing incremental value beyond the context control.

For note entropies `h` and a sorted model-specific FIT reference `R`, canonical
CES remains

`sqrt(F_R(mean(h)) * F_R(max(h)))`,

where `F_R(x) = count(r <= x) / |R|`. ECDF fitting and intervention-threshold
selection remain distinct operations. Localization correctness cannot be
silently substituted for factual-faithfulness adjudication.

## 6. Splits and adequacy gates

The outcome-blind allocation remains 100 FIT, 60 DEV, and 70 locked TEST
issues. Each model is calibrated separately.

Construction eligibility is fixed before model inference. The numerical gates
below apply within each separately reported construction stratum. The
outcome-blind top-five stratum is explicitly coverage-limited on FIT; the
rank-matched stratum reaches exactly 90 eligible FIT items and 58 eligible DEV
items. Neither deficit may be repaired after observing logits or outcomes.

- Exact A--E scoring must pass for every label. At least 90 FIT issues must
  yield aligned, finite initial-note traces with at least two non-EOS tokens.
  A trace that reaches the fixed token ceiling remains eligible when those
  conditions hold; the ceiling event is retained as a censoring diagnostic.
- `CES-UNSUP` requires at least 90 independent FIT issues, eight repositories,
  and 3,000 non-EOS note tokens.
- `CES-FAITHFUL` requires at least 60 independently adjudicated faithful FIT
  issues, eight repositories, and 2,000 tokens; otherwise it is unavailable.
- `CES-ACTION`, if reported, uses the same 60/8/2,000 gate.
- Value fitting requires at least 90 evaluable paired FIT issues and at least
  20 positive-uplift plus 20 nonpositive-uplift issues. Predictions used for
  model selection are issue-grouped out of fold.
- A DEV policy must trigger on at least 15 of 60 issues, remain within the
  frozen 30% budget, expose at least five initially correct decisions to the
  intervention, and have nonnegative empirical utility against both no
  retrieval and budget-matched random. Harm counts and a one-sided bound are
  reported without a population-safety claim.

If no controller passes every DEV deployment guard for a model, its deployed
TEST action fails closed to no retrieval and retains the initial decision. The
model nevertheless remains in the fixed five-model TEST denominator: every
prespecified per-controller admissible comparison and budget-feasible but
nondeployable diagnostic threshold is frozen, and universal evaluator-only
potential outcomes permit honest comparison without TEST-side selection. A
weak always-evidence ceiling is reported as a mechanism boundary rather than
silently dropping that model.

## 7. Required arms

1. menu-only/no-note baseline;
2. decision-note/no-retrieval baseline;
3. always evidence;
4. exact-input-token-count neutral-evidence placebo;
5. budget-matched deterministic random evidence;
6. each frozen scalar trigger, including available CES variants;
7. `CONTEXT`, `LVI-logit`, and `CONTEXT+logit`;
8. evaluator-only hindsight timing oracle.

On TEST, the initial actor state is sealed first. Every prespecified frozen
controller is then scored outcome-free, and the deployed action plus all
comparator trigger schedules are sealed in a second policy-decision artifact.
Only after that seal does the runner collect real-evidence and exact-token
placebo continuations for every admitted issue. These universal `E` and `P`
branches are evaluator-only shadows when the deployed policy did not retrieve;
they can never alter its already sealed no-retrieval action. Universal shadows
are required so always-evidence, random, and controllers with different trigger
sets are evaluated on the same `I/P/E` potential outcomes rather than a
missing-not-at-random subset.

## 8. Outcomes and analysis

Primary mechanism outcomes are wrong-to-correct recovery, correct-to-wrong
harm, change in probability mass on the canonical label, and net utility after
the frozen evidence cost. Evidence is compared with both no retrieval and the
exact-input-token-count neutral placebo. Interventions, note tokens, latency, and invalid or
unavailable items are retained in denominators.

Uncertainty discrimination alone is secondary. Calibration and confidence
intervals use independent issues as units and cluster by repository; note
tokens and repeated branches do not increase sample size. Results are
stratified by repository, single- versus multi-gold construction, initial
correctness, note length, and model.

The complete TEST endpoints, controller sets, repository-stratified bootstrap,
five-model macro-average, multiplicity adjustment, leave-one-repository-out
diagnostics, and reporting rules are frozen in `LCPL_TEST_ANALYSIS_PLAN.md` and
hash-bound before any locked TEST plan is parsed.

## 9. Disk-safe live execution

Formal runs never copy a repository per model or arm. Each pinned source tree
is materialized once with an archive/tree receipt. Public menus are prebuilt
once. The fixed excerpt runs against the sealed tree through a deny-write
reader, with source hashes checked before and after each item. Models are
loaded once and tasks are batched by model. The initial state, outcome-free
policy decision, and final universal-shadow run are separate sealed artifacts.
Saved artifacts contain compact note-token sufficient statistics, five-label
scores, bounded evidence, prompt hashes/counts, and receipts; they contain
neither full prompt-token sequences, full-vocabulary vectors, private labels,
nor workspace clones. Protected evaluation opens the private label only after
verifying the first two seals and reconstructs every policy outcome from its
frozen trigger and common `I/P/E` branches.

## 10. Relationship to full repair

LCPL supplies a sensitive mechanism test suitable for 1--7B actors. It does
not replace full repair. After FIT calibration, DEV selection, and a sealed
TEST freeze, the selected controller is also evaluated in the protected
mini-SWE-agent repair loop on a smaller fixed external set. Near-zero repair
success is reported as a competence floor rather than pooled with LCPL.
