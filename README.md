# Logits on Agents

Research code for testing whether native language-model logits can guide useful
decisions inside a live software-agent loop. The study separates three roles:
predicting when the initial decision is unreliable, choosing which evidence to
inspect, and deciding whether inspected evidence should change the decision.

The canonical implementation is under
[`agentic_grounding_plan/live_agentic_v1`](agentic_grounding_plan/live_agentic_v1).
The repository contains source code, protocols, tests, actor-safe FIT/DEV
manifests, and the manuscript source. Model weights, downloaded repositories,
protected evaluator material, mutable runs, and generated result bundles are
deliberately excluded from Git.

## EVO-X2 / ROCm continuation

An agent porting the project to AMD Linux or preparing larger-model experiments
must begin with
[`EVO_X2_ROCM_HANDOFF.md`](agentic_grounding_plan/live_agentic_v1/EVO_X2_ROCM_HANDOFF.md).
It defines the portability boundary, backend validation, full-logit contract,
Linux evaluator requirements, calibration order, and TEST-blindness rules.

Do not start a large-model FIT run until that document's correctness and
coverage gates pass. Do not reuse Mac/MLX calibration artifacts on ROCm.

## Scientific status

This is active research software. FIT constructs model-specific calibration;
DEV selects policies under frozen constraints; TEST is held back for one locked
application. Diagnostic discrimination and causal policy improvement are
reported separately. No method is assumed to win, including CES.

Read the following before changing the experiment:

1. `agentic_grounding_plan/live_agentic_v1/README.md`
2. `agentic_grounding_plan/live_agentic_v1/EVO_X2_ROCM_HANDOFF.md`
3. `agentic_grounding_plan/live_agentic_v1/PROTOCOL.md`
4. `agentic_grounding_plan/live_agentic_v1/protocols/LOGIT_METRIC_REGISTRY.md`
5. `agentic_grounding_plan/live_agentic_v1/protocols/CALIBRATION_PROTOCOL.md`
6. `agentic_grounding_plan/live_agentic_v1/protocols/LCPL_TEST_ANALYSIS_PLAN.md`

## Large artifacts

Excluded assets must be recreated from pinned upstream revisions or transferred
separately and checked against a checksum manifest. Never commit model weights,
private TEST labels, virtual environments, repository workspaces, or active run
directories. AMD experiments use a new generation and AMD-specific sealed
manifests rather than editing the recorded Mac artifacts.

## Manuscript

The working manuscript is `ces_agentic_study.tex`. Reported results must come
from audited, sealed artifacts; exploratory or partial AMD results should stay
under their generation-specific analysis directory until verified.
