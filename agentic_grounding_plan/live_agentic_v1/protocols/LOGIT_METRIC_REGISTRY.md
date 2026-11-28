# Frozen logit-metric registry for LCPL

<!-- Canonical pre-FIT metric registry. -->

Status: **pre-FIT candidate registry**.  This registry must be hashed into the
study freeze before any formal FIT actor output is inspected.  Metric formulas
may be implemented or corrected before that freeze.  After FIT begins, changes
require a new study version; after TEST begins, no metric, reference, threshold,
or direction may change in the same study version.

## Data separation

- **FIT, separately for each model and execution regime:** construct CES ECDF
  references; estimate feature standardization; train any regularized value
  monitor; and construct the finite threshold grid.  FIT tasks are not
  evaluation examples.
- **DEV, separately for each model:** select one deployable controller subject
  to the frozen trigger-budget and empirical-harm gates.  DEV tasks are not
  headline evaluation examples.
- **TEST:** apply every frozen comparator and the one selected controller once.
  No TEST outcome may change a feature, model, threshold, direction, exclusion,
  or prompt.  The same sealed TEST tasks are used for all five models.

## Native per-token sufficient statistics

For every non-EOS token in the fixed pre-choice decision note, let
`p_t(v)` be the model's full-vocabulary distribution and `y_t` the emitted
token.  Persist scalar sufficient statistics, not full vocabulary vectors:

- predictive entropy `H_t = -sum_v p_t(v) log p_t(v)`;
- selected-token surprisal `N_t = -log p_t(y_t)`;
- maximum probability `C_t = max_v p_t(v)`;
- top-one/top-two probability and logit gaps;
- varentropy `V_t = sum_v p_t(v) (-log p_t(v) - H_t)^2`;
- Rényi-2 entropy `R2_t = -log(sum_v p_t(v)^2)` (a compact collision-
  probability diagnostic/learned-feature candidate, not a standalone controller);
- selected-token rank (ties use the frozen pessimistic convention);
- top-5 and top-20 probability mass, equivalently their tail mass;
- token index, token id, vocabulary size, and the existing alignment and
  finite-value validation fields.

These values come from the same native full-vocabulary forward pass that emits
the token.  Temperature-transformed sampler scores are not uncertainty input.
No extra generation is needed.

Raw logit energy is explicitly excluded because it changes under an additive
shift applied to every vocabulary logit, while the probability-based statistics
above are shift invariant.

## Prespecified note-level summaries

The trace yields the following summaries when the persisted non-EOS span is
aligned, finite, and contains at least two tokens. Reaching the fixed token
ceiling is reported as right-censoring but does not by itself invalidate the
span, matching the finite-length treatment in the source CES experiments:

- entropy: mean, maximum, minimum, median, q90, q95, standard deviation, and
  frozen spike/trajectory summaries;
- selected surprisal: mean, maximum, q90, and standard deviation;
- maximum-probability: mean and minimum;
- probability gap: mean and minimum;
- varentropy: mean, maximum, and q90;
- Rényi-2 entropy: mean and maximum;
- selected rank: mean and q90;
- top-20 tail mass: mean and maximum;
- `log(1 + note token count)`.

The directional convention is fixed so a larger controller score always means
"more reason to acquire evidence."  Confidence and gap summaries are therefore
negated or complemented before thresholding.  Trajectory summaries use thirds
of the realized note; traces too short for a prespecified summary make only that
summary unavailable and never cause silent imputation.

## CES family

Canonical CES uses a model-specific FIT token-entropy reference `R`.  If `F_R`
is its inclusive empirical CDF and a note has mean entropy `Hmean` and maximum
entropy `Hmax`,

`CES = sqrt(F_R(Hmean) * F_R(Hmax))`.

High CES triggers evidence.  The primary CES reference is unsupervised and uses
all eligible FIT note tokens.  A correct-action-conditioned reference may be
reported only as a clearly named supervised ablation; it is not silently called
canonical CES.  Any faithfulness-labelled CES variant requires an independently
sealed FIT-only label artifact and must state its label source.

## Action-space logit family

Let `q_i` be the five path probabilities after the frozen five-rotation cyclic
log-linear pool. The same balanced scorer is run once without a generated note
and once conditioned on the label-free decision note. Prespecified scores are:

- normalized choice entropy `-sum_i q_i log(q_i) / log(5)`;
- one minus maximum path probability;
- one minus the top-one/top-two probability gap;
- selected-path NLL;
- rotation instability: Jensen--Shannon divergence among the five path-aligned
  probability vectors before pooling.
- note-free normalized choice entropy and its associated confidence, margin,
  selected-path NLL, and rotation-instability diagnostics;
- note-influence instability: Jensen--Shannon divergence between the note-free
  and note-conditioned pooled path distributions, plus diagnostic top-path,
  entropy, and margin changes.

The first four are direct decision uncertainty. Rotation instability measures
prompt/label sensitivity and is reported separately from epistemic uncertainty.
The note-free score avoids treating a rationale that already names one path as
independent confidence evidence; note-influence instability measures how much
that self-generated rationale moves the decision. Because all menus have five
actions, normalized and unnormalized choice entropy are monotone equivalents;
only one enters a learned monitor.

## Learned logit-only monitor

One regularized, FIT-only model may combine the fixed, nonredundant
prespecified note and action feature set to predict the
evidence-minus-token-matched-placebo effect. Features are standardized from FIT
only. Ridge alpha is fixed at 1.0 before FIT; neither hyperparameters nor the
feature set are selected from FIT outcomes. Grouped leave-one-repository-out
FIT predictions are retained as an honest training diagnostic, not used to
tune the model. The final model is fit on all eligible FIT issues, and DEV alone
selects its trigger threshold. Context features are excluded from this model so
the paper can test the claim that native logits add value. Separate
context-only and context-plus-logit models remain required comparators.

## Controller and diagnostic roles

To limit multiplicity and DEV overfitting, standalone controller candidates are
canonical CES, entropy mean, entropy maximum, selected-surprisal mean,
note-conditioned normalized choice entropy, note-free normalized choice
entropy, one-minus note-conditioned choice margin, rotation instability,
note-influence instability, and the learned logit-only value monitor. The
remaining summaries are inputs/ablations and discrimination diagnostics, not an
unlimited controller search.

Each eligible controller receives the same finite FIT-derived threshold grid.
DEV selects at most one deployable primary policy per model under the same
budget and harm constraints.  Budget-feasible but safety-inadmissible policies
may be frozen as explicitly nondeployable diagnostics.  TEST comparisons include
no guidance, always retrieve, budget-matched random retrieval, token-matched
placebo, context-only, every frozen standalone logit comparator, and the selected
policy.  Multiplicity-adjusted intervals/tests accompany claims that compare
several logit metrics.

## Metrics that require additional inference

Semantic entropy, sampling disagreement, ensemble mutual information, MC-dropout
mutual information, and self-consistency are not recoverable from one greedy
token trace.  They require multiple generations or model passes and therefore
belong to a separately costed ablation, not to the zero-extra-pass logit family.
Evidence-vs-neutral logit deltas are also post-retrieval signals: they may study
accept/retry/stopping decisions, but they cannot be used retrospectively as a
pre-retrieval trigger.
