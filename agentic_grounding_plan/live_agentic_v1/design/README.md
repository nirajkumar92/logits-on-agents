# Prespecified statistical design

The JSON in this directory is a design artifact. Its simulations use synthetic
random effects and assumed recovery/harm probabilities. They are sensitivity
curves, not results from Gemma, Mistral, CES, or the live controller.

## Independent units

- FIT: 40 issues per model.
- DEV: 20 issues per model.
- TEST: 70 fresh issues per model across 11 repository strata.
- The five models repeat each TEST issue. A model-task pair is not a new task
  cluster, and tokens/turns/checkpoints never count as independent samples.

The primary pooled estimand first averages the paired policy-minus-P0
difference across models within each issue, then gives each issue equal weight.
Every model is also reported separately.

## What 40/20/70 can support

Forty FIT issues support a small regularized monitor and grouped out-of-fold
predictions. They do not support an unrestricted formula or interaction search.
The learned monitor is unavailable for a model unless at least 10 independent
FIT issues show positive intervention value and 10 show nonpositive value.

Twenty DEV issues are a fragile threshold-selection sample. Even zero harms in
20 exposed successes gives a one-sided 95% binomial upper bound of about 13.9%,
so the DEV 10% harm ceiling is an empirical admissibility rule, not a population
guarantee. The threshold grid is capped and stability/abstention are reported.

Seventy TEST issues give substantially more sensitivity for a consistent pooled
five-model effect than for small model-specific effects. Power remains governed
by the fraction of failures that the fixed check can recover, the rate at which
it damages successes, trigger frequency, baseline competence, and repository
correlation. The JSON reports all assumptions rather than presenting one
optimistic power number.

## Confirmatory hierarchy

The DEV-selected logit-only value monitor is tested in this order, stopping at
the first failure:

1. positive pooled net utility versus structured no-controller P0;
2. positive pooled resolution difference versus P0;
3. positive pooled net utility versus budget-matched random checking;
4. positive pooled net utility versus the DEV-selected scalar logit trigger.

Each step uses one-sided alpha 0.05 only after the preceding step passes.
CES-SUP/CES-UNSUP model-specific comparisons are a separate Holm-adjusted
secondary family. Effect sizes and intervals are reported even when a gate
fails.

## Required actual-data diagnostics

The final analysis uses paired resolution counts, recovered/damaged successes,
task-level sign-flip randomization, repository-stratified task bootstrap, and
leave-one-repository-out sensitivity. FIT/DEV diagnostics include task-count
subsampling of the CES reference, cluster bootstraps of thresholds, candidate
selection frequency, ridge coefficient stability, reference coverage, ties,
and maximum-factor saturation.

Do not open TEST if the always-check arm has no recoverable ceiling, a FIT model
lacks positive/negative task clusters, or DEV cannot select an admissible policy.
