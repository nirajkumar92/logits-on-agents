"""Post-hoc FIT-to-DEV comparisons of published uncertainty controllers.

The package is deliberately separate from the frozen primary calibration
pipeline.  It reuses sealed FIT/DEV trajectories, never opens TEST, and makes
the post-hoc status of the amended hypotheses explicit in every output.
"""

from .metrics import (
    conformal_quantile,
    know_no_prediction_set,
    roc_auc,
    spearman_correlation,
    targ_prefix_metrics,
    uala_single_inference_metrics,
)

__all__ = [
    "conformal_quantile",
    "know_no_prediction_set",
    "roc_auc",
    "spearman_correlation",
    "targ_prefix_metrics",
    "uala_single_inference_metrics",
]
