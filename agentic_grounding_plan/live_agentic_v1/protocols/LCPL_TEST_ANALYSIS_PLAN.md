# Prespecified LCPL TEST analysis

<!-- Canonical pre-TEST analysis specification. -->

Status: **revision 3, frozen before protected DEV outcomes and before any TEST
access**.  Revision 1 supplied a complete method checklist but left several
selection and budget rules underspecified.  Revision 2 separated the three
decision stages and fixed the budgets, but retained selected-file potential-
outcome notation.  Revision 3 indexes every offered candidate, fixes the other
stages during component comparisons, and defines the end-to-end composition.
All earlier sealed receipts are retained; revision 3 supersedes them for
analysis.  FIT and DEV results may determine only the choices explicitly
allowed below.  No TEST output may alter an endpoint, denominator, contrast,
controller, threshold, direction, exclusion, or plot.

Revision 3 was written after the five-model FIT diagnostics were available and
after outcome-blind DEV actor collection had begun, but before any protected
DEV label or outcome was opened.  Consequently, methods in the original
pre-FIT registry and methods added by the pre-DEV literature comparison are
identified separately.  Both may be evaluated honestly on TEST, but only the
former are described as pre-FIT hypotheses.

## Units and potential outcomes

The independent analysis unit is one frozen software issue.  Repeated note
tokens, five label rotations, placebo/evidence branches, and five model runs do
not create additional independent issues.  Repository and task identifiers are
retained for clustered analysis.

For model `m`, task `i`, and offered candidate file `j`, the protected
evaluator exposes the following precommitted binary localization outcomes:

- `I_mi`: the initial no-inspection decision is the canonical patch file;
- `P_mij`: the direct choice after the exact-token-count neutral branch for
  candidate `j` is correct;
- `E_mij`: the direct choice after the real excerpt from candidate `j` is
  correct.

The corresponding probability mass on the canonical file is recorded as a
continuous secondary outcome.  The TEST collector must save the real and
neutral branch for every offered candidate, not only the model's initial top
choice.  These universal branches are evaluator-only shadows unless selected
by the already sealed online policy; they never alter that policy's trajectory.

Let `A_mi` be a frozen acquisition rule selecting one candidate before any
candidate is read, `Z_mi` a frozen inspection trigger, and `G_mi` a frozen
post-inspection gate that either accepts the selected branch's revised decision
or retains the initial decision.  Write `E^A_mi = E_mi,A_mi` and similarly for
`P^A`.  The real-evidence policy outcome is
`Y_mi = I_mi` when `Z=0` or `G=0`, and `Y_mi = E^A_mi` when `Z=1,G=1`.
The matched-neutral policy substitutes `P^A` for `E^A` while retaining the same
trigger, acquisition rule, and gate schedule.  Policy uplift is `Y-I`;
information-specific uplift is the real-policy outcome minus its matched-neutral
outcome.  Recoveries and harms are the corresponding discordant transitions
from the initial decision.

No guidance is `I`.  Always-evidence and always-placebo are defined only after
their acquisition rule is named; the default component-isolation rule is the
initial top-ranked candidate.  A frozen budget-matched random trigger uses its
committed namespace and task IDs, never a TEST outcome.  The hindsight oracle
may select the best saved candidate only for evaluator headroom and is not a
deployable method.

## Three decision stages

The study contains three distinct decisions, and their methods are never
pooled into one winner table:

1. **Reliability / inspection trigger:** using only the initial state, decide
   whether the current repository decision warrants an inspection.
2. **Acquisition:** conditional on inspecting, rank the unread candidate files
   using only information available before any file is opened.
3. **Acceptance:** after one file has been read, decide whether its content
   should change the initial repository decision.

An end-to-end policy may compose one acquisition rule with one acceptance
rule, but its result is reported in a fourth, explicitly compositional table.
Post-inspection logits cannot be credited with choosing an unread file, and a
pre-inspection error score cannot be credited with deciding whether a specific
observation is trustworthy.

Component comparisons hold the other stages fixed.  Trigger methods use the
initial top-ranked candidate and always accept its direct revised decision.
Acquisition methods inspect on every issue and always accept the chosen direct
revision.  Acceptance methods inspect on every issue, using the initial
top-ranked candidate.  These always-inspect component tables are causal
diagnostics, not deployment policies.  The end-to-end table then combines a
frozen trigger, acquisition rule, and acceptance gate and reports the actual
inspection budget.  No component may borrow the best downstream stage
separately for each row.

## Policy sets frozen per model

Each model is calibrated independently.  TEST receives:

1. the overall DEV-selected deployable controller, or fail-closed no retrieval
   when none passed every guard;
2. the best DEV-admissible threshold for each prespecified controller family;
3. one best budget-feasible but nondeployable diagnostic threshold for a family
   with no admissible rule, clearly labeled as such;
4. no guidance, always evidence, always placebo, and budget-matched random;
5. the context-only, logit-only, and context-plus-logit learned monitors; and
6. the evaluator-only hindsight oracle.

The comparison is not restricted to the eventual DEV winner.  Every method
listed below must receive a DEV result and, when its required statistic is
available, a frozen TEST policy.  A method with no admissible DEV threshold is
reported as unavailable for deployment and carries its prespecified
budget-feasible diagnostic rule into TEST; it is never silently dropped.

The complete pre-inspection scalar family is:

- canonical CES, correct-decision-reference CES as a supervised ablation, and
  inverse CES as a directional sensitivity analysis;
- mean and maximum token entropy, selected-token NLL, action entropy with and
  without the generated note, one-minus action margin, label-rotation
  instability, and decision-note influence;
- TARG-style prefix entropy and prefix-margin uncertainty;
- UALA minimum, positional entropy, and positional log-sum, together with the
  FIT-only note-length residuals and note length itself as a non-logit control;
- FLARE-style least-token confidence, EGB-style action entropy, and the
  action-space margin score;
- the Jev-style bounded-choice confidence gate, represented once by
  one-minus maximum action probability; and
- FIT-trained logit-only, context-only, and context-plus-logit ridge monitors.

The methods above have three scientific roles.  The **pre-FIT core family** is
canonical CES, mean and maximum entropy, selected-token NLL, action entropy
with and without the note, one-minus action margin, rotation instability,
decision-note influence, and the frozen learned monitors.  The **pre-DEV
literature family** is TARG, UALA, FLARE, EGB, KnowNo, and the Jev-style gate;
their formulas were fixed after FIT diagnostics but before protected DEV
outcomes.  Correct-decision-reference CES, inverse CES, UALA length residuals,
and note length are **ablations or controls**.  These labels remain attached to
the rows on DEV and TEST and prevent a post-FIT addition from being described
as a pre-FIT confirmatory method.

KnowNo's conformal action set is evaluated as a set-valued policy rather than
as another scalar AUROC row.  The acquisition comparison includes the initial
top choice, deterministic random choice, runner-up, least-likely negative
control, pre-action-logit selector, public-context selector, and their combined
selector.  The post-inspection comparison includes post-real logits,
real-versus-neutral evidence contrast, switch-value features, their combined
models, and the prespecified two-stage acquisition-plus-acceptance gates.

For every continuous method, DEV and TEST report three complementary views:

1. threshold-free error and benefit ranking (AUROC and AUPRC);
2. the policy induced by its frozen FIT/DEV calibration, without TEST tuning;
3. a common inspection-budget comparison, with deterministic tie breaking and
   the same number of interventions for every eligible method.

The harmonized scalar threshold grid is the strict rule `score > threshold`
at FIT quantiles 0.70, 0.75, 0.80, 0.85, 0.90, and 0.95, separately for each
model.  DEV contains 58 issues.  A deployable threshold must trigger at least
15 and at most 17 issues, satisfy every frozen harm and noninferiority guard,
and is ordered by policy accuracy, information-specific uplift, total uplift,
fewer triggers, method identifier, and threshold, in that order.  A method's
source-native calibration is additionally retained when it differs from the
harmonized grid: the source-inspired UALA entropy and log-sum rules use their
0.90 correct-FIT quantiles, and KnowNo uses split conformal calibration at
alpha 0.10.  Source-native and harmonized results are separate columns, not
interchangeable opportunities to choose the better one.

The common-budget view selects exactly the 15 highest-scoring DEV issues and
the 18 highest-scoring TEST issues (ceil(0.25 times the split size)); task ID
breaks exact ties.  It uses no outcome but ranks the complete split, so it is
labelled a fixed-budget batch diagnostic rather than an online fixed-threshold
policy.  The calibrated TEST policy instead applies its frozen numerical
threshold unchanged and may therefore trigger on a different number of TEST
issues.  Both views are required.

The metric registry and DEV receipt provide the exact availability status.
TEST never chooses the best threshold, metric, feature direction, or method.
Semantic entropy, sampling disagreement, ensemble or dropout mutual
information, self-consistency, and SAUP are not reconstructed from a single
greedy decision trace.  They require additional model passes or sequential
trajectories and therefore remain a separately costed experiment rather than
being approximated under a familiar name.

## Primary questions

The main mechanism question is whether the frozen **best logit-only controller**
has positive information-specific uplift over its matched-placebo policy and
positive total uplift over no guidance.  The main incremental-value question is
its paired TEST difference from the frozen context-only controller.  These are
reported for every model and as a fixed five-model macro-average.

The CES question is narrower: whether the frozen canonical CES controller
produces positive information-specific and total uplift, and how it compares
with the other frozen logit controllers.  A CES failure does not become a
failure of all logit-based control; a different logit metric wins only if its
held-out TEST interval/evidence supports that conclusion.

The selected overall policy is a deployment-style result.  If DEV selects a
context-only rule, the paper says so rather than relabeling it as a logit result.

The full method table is a required result, not an exploratory appendix used
only when favorable.  It is reported separately for (i) predicting an initial
error, (ii) choosing which file to inspect, and (iii) deciding whether the
observed evidence should change the decision.  This separation prevents a
strong error detector from being presented as an agent improvement when its
interventions do not repair decisions.

## DEV selection before TEST

DEV freezes two different results.  First, it selects at most one deployable
controller per model under the existing guards; these five possibly different
policies answer the deployment question.  Second, it selects one **global
logit-only method family** for the paper's cross-model claim.  That family uses
model-specific FIT calibration and DEV thresholds, but the method identifier
is shared across all five models.  A model with no admissible threshold for
that family takes the fail-closed no-inspection action and remains in the
macro-average.

The global family must have an admissible rule on at least three of five
models.  Eligible families are the deployment-eligible pre-FIT core logit
rules and pre-DEV literature rules, including KnowNo and the learned logit-only
monitor.  Context models, note length, correct-decision-reference CES, inverse
CES, hindsight oracles, and other ablations cannot win this selection.
Eligible families are ordered by equal-weight five-model DEV macro
policy uplift over no guidance, then macro information-specific uplift over
placebo, then fewer total harms, fewer total triggers, and finally the
lexicographic method identifier.  A family is ineligible if either macro
uplift is negative.  This complete ordering is outcome-dependent only through
DEV and is sealed before TEST.  If no family is eligible, the global policy
fails closed and the main logits-help claim is negative.

The primary logit-only end-to-end policy then uses that global trigger family,
the frozen `pre_action_logits` acquisition rule, and one globally selected
logit-only acceptance family.  Acceptance candidates are `post_real_logits`,
`paired_evidence_contrast`, `paired_switch_lve`, `combined_logits`,
`post_real_agent__paired_information_cross_gate`, and
`combined_agent__paired_information_cross_gate`.  The same at-least-three-model
eligibility rule and the same macro-uplift, information-uplift, harm, cost, and
lexicographic ordering apply.  A gate that needs the neutral branch is charged
for that extra online scoring pass.  If no acceptance family is eligible, the
end-to-end policy retains the direct post-read decision and records that the
acceptance stage failed to select a gate.

Two frozen compositions are mandatory controls.  The context-only composition
uses the context reliability monitor, `pre_context` acquisition, and the
context-only acceptance model.  The hybrid composition uses the
context-plus-logit reliability monitor, `pre_context_plus_action_logits`
acquisition, and the context-plus-combined-logit acceptance model.  These are
chosen by the same DEV rules and applied unchanged on TEST.  They determine
whether logits add value beyond ordinary repository context.

The confirmatory TEST hierarchy is: (1) global logit-only end-to-end policy
uplift over no guidance; (2) its information-specific uplift over
token-matched placebo; and (3) its paired difference from the context-only
composition, with the hybrid composition reported as a key secondary result.
The canonical CES comparison is a named key secondary result.  Per-model
winners, all other scalar methods, and source-native literature rules are
secondary comparisons; ablations are descriptive.

## Estimation and uncertainty

- Every displayed accuracy/effect is a paired task mean with its numerator and
  denominator.  Percentages without counts are prohibited.
- Per-model 95% intervals use a fixed-benchmark repository-stratified task
  bootstrap with seed `20261122` and exactly 10,000 resamples. Within every
  resample, each repository contributes its original number of tasks, sampled
  with replacement. Repositories
  remain fixed strata; this interval does not imply sampling from all software
  repositories.
- The five-model macro-average gives equal weight to models.  Its bootstrap
  resamples task IDs within repository once and retains all five model outcomes
  for each sampled task, preserving cross-model dependence.
- Exact discordant-pair/McNemar intervals or tests are a sensitivity analysis
  for binary paired contrasts; they do not replace the repository-aware
  interval.
- Simultaneous max-|t| bootstrap intervals cover the joint family of all
  available per-model and five-model-macro scalar-logit-versus-no-guidance and
  scalar-logit-versus-context comparisons. Studentization uses the standard
  deviation across the same 10,000 bootstrap replicates; a zero-variance
  contrast receives its point interval. Unadjusted exploratory values are
  labeled.
- With few repositories, leave-one-repository-out effect vectors are always
  shown.  A claim that reverses under one repository deletion is described as
  fragile.

Multiplicity is separated by decision stage.  The three confirmatory
cross-model contrasts use Holm correction.  The pre-FIT scalar reliability
family receives simultaneous max-|t| intervals.  The pre-DEV literature
family uses Holm-adjusted paired tests within that family.  Acquisition,
acceptance, and composed end-to-end policies are three separate secondary
families.  Ablations and unavailable-method diagnostics do not enter a winner
family and are labelled descriptive.  No adjustment pools incomparable stages
merely to obtain one large method count.

The finite TEST set is the estimand.  No token-level pseudo-replication, naive
pooling across models, post-hoc task removal, or normal approximation based on
the number of tokens is permitted.

## Required reporting

The headline table contains, per model and macro-average: initial accuracy;
always-evidence accuracy; selected-logit trigger count; selected-logit policy
accuracy; uplift versus no guidance; information-specific uplift versus
placebo; recoveries; harms; and the context-only paired difference.  Availability
and nondeployable status are explicit cells rather than omitted rows.

The headline figure supplements rather than replaces the table:

1. a forest panel of policy-minus-no-guidance effects with 95% intervals;
2. a forest panel of information-specific evidence-minus-placebo effects;
3. a recovery-versus-harm panel with trigger counts; and
4. a compact per-model heat map comparing frozen CES, raw entropy, Choice-H,
   learned logit, context, and context-plus-logit policies.

Secondary figures show scalar discrimination for initial error and positive
evidence benefit, trigger calibration curves, and leave-one-repository-out
effects.  AUROC/AUPRC are diagnostic and cannot substitute for policy uplift.

In addition, one complete per-model comparison table reports every eligible
method named above at its frozen calibrated rule and at the common action
budget.  Required columns are trigger count, policy accuracy, uplift over no
guidance, information-specific uplift over token-matched placebo, recoveries,
harms, and uncertainty intervals.  A second compact table reports AUROC/AUPRC
for error prediction and positive intervention benefit.  The five-model
macro-average gives each model equal weight.  Rows that are algebraically
duplicate (for example, the Jev confidence transform and its underlying
maximum action probability) appear once with both names noted; unavailable
methods receive an explicit reason.  Multiplicity-adjusted comparisons are
reported for the complete prespecified family, not only for the best-looking
method.

Every method table also reports online information cost: number of generated
tokens, additional scoring forward passes, action rotations, whether a
note-free pass is required, and whether the method needs a batch of issues.
Wall-clock time is reported when it was recorded directly and is otherwise
marked unavailable.  Methods reconstructed from the same saved trace share
the same actor outcome but not necessarily the same online inference cost.
This cost table is required for claims that a logit rule is a practical agent
controller.

## Missingness and protocol failures

The locked catalog reports all pre-model construction failures.  Once an item
is admitted, failed or unscoreable actor traces remain in the denominator.  A
controller-specific unscoreable state takes its frozen no-retrieval action.
For the all-candidate study, branch completeness means one real and one
exact-token neutral continuation for every offered candidate.  A missing
candidate branch cannot be replaced by the initial top choice or removed only
for methods that would have selected it.  Model crashes, invalid label
scoring, source-integrity failures, and missing branches are reported
separately and cannot be silently discarded.  Any
implementation failure that could depend on TEST content stops the affected
study version rather than prompting a code change and continuation under the
same freeze.

## Interpretation rule

A logits-based method supports the paper's proposed story only if it improves
held-out policy outcomes, not merely if it correlates with errors.  If logits
fail to add value beyond context, or if evidence itself rarely helps, the paper
reports that boundary as the result.  CES is preferred only when held-out
results justify it; otherwise the strongest prespecified logit metric becomes
the candidate contribution, and CES is retained as an honestly negative or
conditional baseline.
