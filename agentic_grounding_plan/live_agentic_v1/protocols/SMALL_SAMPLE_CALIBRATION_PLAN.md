# Small-sample calibration-efficiency diagnostic

Status: **frozen on 2026-11-23 before the action-aware FIT study was
completed**.

This is a practical, explicitly post-protocol extension to the prespecified
calibration-stability analysis. The original analysis remains unchanged at
30, 45, 60, 75, and 90 FIT issues. This extension adds 10- and 20-issue
points to ask how much ordinary model-specific calibration data a deployment
would need. It is diagnostic only: it cannot admit or remove a controller,
change a score or direction, select a threshold, or authorize TEST.

## Inputs and separation

- Use only the complete, sealed FIT denominator for one model, execution
  regime, and menu-construction stratum.
- Bind the output to that model's existing prespecified FIT-stability receipt.
- Never open DEV or TEST artifacts, labels, scores, or outcomes.
- Preserve whole issues as the sampling unit and sample within repository
  strata.
- Report this extension separately from the original prespecified analysis.

## Resampling design

- Seed: `20261122`, matching the original stability analysis.
- Replicates at each non-full size: `200`.
- Added issue counts: `10` and `20`; the complete FIT denominator is included
  once as an exact reference point.
- Sample without replacement using the same deterministic proportional
  repository allocation as the original analysis. Include at least one issue
  from each repository whenever the requested size permits.

## Quantities reported

For CES, report token-reference ECDF distance from the complete FIT
reference, agreement of leave-one-issue-out CES scores, threshold movement,
and overlap of the induced trigger sets. For every other frozen scalar score,
report threshold movement and trigger-set overlap while keeping score
construction fixed. If an outcome-fitted ridge monitor passed its original
FIT availability gate, refit it within each subset and report coefficient and
prediction stability. An unavailable fitted monitor remains unavailable.

The paper must show the complete calibration-size curve by combining these
10- and 20-issue points with the untouched 30/45/60/75/90 receipt. No model,
metric, size, or replicate may be suppressed because it is unstable.

## Interpretation

There is no universal task count that makes calibration sufficient. The
study reports where reference, threshold, trigger membership, and any fitted
predictions plateau for each model. A practical recommendation may use the
smallest count that is consistently stable across models, but this extension
cannot be used to retune the deployed controller after inspecting DEV or
TEST.
