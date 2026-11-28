# Prespecified FIT calibration-stability analysis

Status: **frozen before any LCPL v4 FIT result was inspected for this analysis**.

This analysis is diagnostic only. It cannot add or remove a controller, alter
a feature, change a direction, choose a threshold, relax an availability gate,
or authorize TEST. Its purpose is to quantify whether the per-model FIT
reference, frozen threshold candidates, and fixed ridge fits are stable enough
to interpret.

## Inputs and identity

- Use only the complete sealed FIT denominator for one model, execution
  regime, and menu-construction stratum.
- Use the already sealed FIT calibration bundle for that same identity.
- Never open DEV or TEST inputs, labels, scores, or outcomes.
- Preserve whole issues as the sampling unit and stratify sampling by
  repository.

## Deterministic resampling design

- Seed: `20261122`.
- Replicates per non-full calibration size: `200`.
- Requested issue counts: `30, 45, 60, 75, 90`; omit counts larger than the
  eligible denominator and always include the full eligible denominator.
- Sample without replacement within repositories. Repository allocations use
  deterministic proportional largest-remainder allocation, with at least one
  issue per repository whenever the requested size permits.
- A full-denominator point is evaluated once because every resample is
  identical.

## CES reference stability

For each size and replicate:

1. pool all non-EOS entropy tokens from sampled scoreable FIT issues;
2. compare the sampled token ECDF with the full FIT token ECDF using the
   two-sample Kolmogorov--Smirnov sup distance;
3. recompute canonical CES for sampled issues using leave-one-whole-issue-out
   references;
4. compare those scores with the corresponding full-FIT leave-one-issue-out
   scores by Pearson correlation and mean absolute difference; and
5. compare the six prespecified CES threshold quantiles and their induced
   full-denominator trigger sets.

No outcome enters the CES reference or its threshold-quantile construction.

## Frozen-score threshold stability

For every controller admitted to the sealed FIT threshold grid, hold its
already frozen FIT score construction fixed. Re-estimate each prespecified
quantile threshold from repository-stratified subsets, then report:

- signed and absolute threshold change from the full-FIT value;
- trigger-fraction change when applied to the full eligible score map; and
- Jaccard overlap with the full-FIT triggered set.

This isolates finite-sample threshold variability from score-refitting
variability. It does not replace the separately reported CES-reference and
ridge-refit analyses.

## Ridge coefficient stability

For the primary evidence-minus-token-matched-placebo target and each of the
fixed logit-only, context-only, and context-plus-logit feature sets:

- refit alpha-1.0 ridge on each repository-stratified subset;
- retain the full-FIT feature construction, including its leave-one-issue-out
  CES feature, so this analysis isolates coefficient rather than reference
  variability;
- compare raw-scale coefficient vectors by cosine similarity and sign
  agreement; and
- compare subset-fit and full-fit predictions over the complete eligible FIT
  record set using correlation, RMSE, and mean absolute difference.

## Reporting rule

Report the full distribution summary at every available size. Do not delete a
model, metric, size, or replicate because it is unstable. Instability weakens
the interpretation of a controller; it never licenses retrospective tuning.
