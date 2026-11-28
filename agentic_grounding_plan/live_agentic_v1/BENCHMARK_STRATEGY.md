# Benchmark strategy: sensitivity without toys

Status: preregistration draft; no formal model outcomes collected.

## Why one benchmark is insufficient

Full issue resolution can be at floor for a 1--7B local model even when the
model sometimes makes repairable decisions.  Conversely, a synthetic command
classification task can show a clean entropy correlation while saying little
about an actual agent loop.  The study therefore separates the causal
decision-level question from end-to-end software-repair competence.

## Tier 1: Live Canonical-Patch Localization

The primary sensitive mechanism benchmark is defined in
`protocols/LCPL_PROTOCOL.md`. On real pinned SWE-bench Lite repositories, the actor must
localize one canonical gold-patch source file among five plausible paths. The
controller acts on the actor's native logits before one deterministic
selected-file inspection. A reconsideration-only placebo distinguishes new
repository evidence from a second inference pass.

This tier is suitable for every 1--7B model because it does not require the
actor to synthesize a complete patch. It is not called full repair or general
next-action utility. Public menus are frozen before inference and private gold
localization is opened only by the post-inference evaluator.

## Tier 2: locally reverified SWE-bench Lite repairs

The primary development/evaluation pool consists of real GitHub issues from
SWE-bench Lite.  Allocation is outcome-blind and fixed before model runs.  A
task becomes eligible only if an evaluator-private preflight establishes:

1. the pristine public environment runs;
2. the protected fail-to-pass tests fail on the base commit;
3. the official gold patch makes those tests pass;
4. the pass-to-pass tests remain passing.

This is infrastructure/oracle qualification, not filtering for tasks that the
study models happen to solve.  Model outputs are never consulted when selecting
or replacing tasks.

## Tier 3: paired full-repair decision interventions

At an outcome-blind sampled pre-action checkpoint, clone the exact repository,
transcript, proposal, and phase-seed state.  One branch continues without a
check; the other applies the fixed read-only evidence check and one
reconsideration.  Compare protected resolution, fail-to-pass progress,
pass-to-pass regressions, invalid actions, and cost.

This is the higher-ecological-validity mechanism test. It asks whether a logit
score selects states with positive protected repair utility. LCPL remains the
primary sensitive test when the actor cannot finish whole issues; the two
endpoints are reported separately.

## Tier 4: official SWE-bench Verified Mini external validation

After the controller and threshold are frozen, run all five models on the
official 50-task SWE-bench Verified Mini set without task substitution based on
model performance.  It is a random 50-task subset of the 500-task,
human-validated SWE-bench Verified benchmark and uses real issues from 12
Python repositories:

- <https://hal.cs.princeton.edu/swebench_verified_mini>
- <https://www.swebench.com/verified>

This tier is external validation, not another tuning set.  Near-zero resolution
for a small model is reported as a floor effect.  Decision-level results and
task-level results are never pooled into one endpoint.

## Model competence and exclusions

Engineering smoke uses previously studied tasks and cannot enter the paper's
effect estimates.  It checks that each model can parse the action protocol,
inspect/test/edit a repository, emit usable same-pass logits, and occasionally
produce nonzero protected progress.  A model failing the frozen competence
gate remains in the transparency table and external benchmark; it is excluded
only from claims requiring an operational actor.  We do not select easier
formal tasks after seeing which ones a model solves.

## What does not count as paper evidence

Fake environments, mocked commands, arithmetic word problems, and parser unit
tests validate implementation only.  They cannot support the scientific claim.
The minimum evidential unit is a live state in a real repository with an actual
sandboxed action and evaluator-protected outcome.
