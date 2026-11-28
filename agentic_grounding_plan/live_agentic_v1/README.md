# Live agentic logit-control study

This directory contains the redesigned, closed-loop study. It is deliberately
separate from `../study`, whose completed experiment measured hallucinations in
detached reports and did not intervene in the agent loop.

The scientific question here is causal:

> Can information available from the actor model's native logits identify a
> live decision at which one fixed evidence-check intervention improves the
> final trajectory, at a matched intervention and compute budget?

## AMD/EVO-X2 continuation

The Linux/ROCm port and planned larger-model cohort have a separate operating
brief in [`EVO_X2_ROCM_HANDOFF.md`](EVO_X2_ROCM_HANDOFF.md). An agent working on
the EVO-X2 must read that brief and the protocol files it names before changing
code or starting inference. The AMD cohort is a new calibration and execution
regime; it must not reuse Mac/MLX thresholds, overwrite the five-model Mac
generation, or access protected TEST material before its own pre-TEST freeze.

Canonical supervised and unsupervised CES are included as prespecified
comparators. CES is not assumed to be the best score. The primary candidate is
a per-model, logit-only value-of-checking monitor trained on paired live
branches. All scalar and learned candidates are selected without using the
untouched TEST outcomes.

## Directory contract

- `core/`: canonical sealing, hashing, and branch primitives. Formal code uses
  `core/artifacts.py` and does not import the legacy full-agent loop.
- `models/`: the native MLX adapter, pinned-model loader, and all five local
  checkpoint directories.
- `harness/`: actor-side decision menus and evidence acquisition.
- `data/`: frozen catalog construction and source materialization.
- `runtime/`: formal FIT/DEV actor execution and the locked online TEST runner.
- `calibration/`: the per-model FIT calibration implementation; generated
  calibration bundles are stored in versioned output subdirectories. The
  downstream-only `calibration/stability.py` computes sealed FIT-only CES
  reference, frozen-threshold, and ridge-refit stability curves without
  opening DEV or TEST or changing a deployed controller.
- `test_protocol/`: one-way TEST freeze and actor-safe TEST catalog logic.
- `evaluation/`: protected FIT/DEV and TEST outcome opening.
- `analysis/`: the prespecified repository-aware TEST analysis and the
  downstream-only `reporting.py` renderer for deterministic CSV, table, forest,
  recovery/harm, and metric-heatmap paper artifacts. The renderer consumes the
  sealed analysis and cannot select or refit a controller. Locked analysis
  reports both the primary no-retrieval structured-note baseline and the
  separately collected menu-only/no-note baseline, so evidence-check uplift is
  not conflated with the value of generating a rationale.
- `paper_outputs/`: content-addressed manuscript build receipts and, only after
  the one-way TEST analysis completes, generated tables and figures. The
  current `pre_results_build_receipt.json` explicitly records that the clean
  standalone PDF contains no authorized sealed TEST claims.
- `protocols/`: method, calibration, metric-registry, and analysis contracts.
- `protocols/LCPL_EXECUTION_DEVIATIONS.md`: append-only, pre-outcome disclosure
  of execution-regime deviations and their narrowly scoped reporting rules.
- `protocols/CES_SOURCE_IMPLEMENTATION_AUDIT.md`: page-level reconciliation of
  the source CES construction and variants with the live implementation,
  deliberate held-out changes, domain limits, and theory errata.
- `tests/`: all unit and synthetic end-to-end protocol tests.
- `environment/` and `scripts/`: exact package lock and local bootstrap entrypoint.
- `scripts/run_fit_dev.py`: the no-TEST sequential orchestrator. For each
  model it runs FIT actor collection, protected evaluation, FIT calibration,
  sealed FIT-only stability diagnostics, and only then DEV generation and
  selection if the FIT gate is available.
- `scripts/run_locked_test_study.py`: the explicit-authorization, all-model
  TEST orchestrator. It creates and immediately re-verifies the one-way
  five-model FIT/DEV freeze, constructs the actor-safe TEST catalog, runs each
  model in a separate process, evaluates the complete denominator, then emits
  the sealed analysis and deterministic paper-reporting bundle.
- `PORTABILITY.md`: the exact self-contained/deletion boundary.
- root-level `lcpl_*.py`, `episode_runner.py`, `branch_runner.py`,
  `decision_menu_*.py`, `mlx_adapter.py`, and `fetch_v2_sources.py` are thin
  compatibility shims only; new code must use the modular package paths.
- `PROTOCOL.md`: evolving protocol; it is marked frozen only after all adapter,
  parser, sandbox, competence, and intervention-ceiling gates pass.
- `protocols/LCPL_PROTOCOL.md`: the disk-safe, real-repository decision benchmark used
  when full repair is at a competence floor for 1--7B actors. It limits its
  claim to canonical patch-file localization and retains full repair as an
  external validation tier.
- `protocols/CALIBRATION_PROTOCOL.md`: separates per-model CES reference fitting on FIT
  from controller/threshold selection on DEV and locked application on TEST.
- `protocols/CALIBRATION_STABILITY_PLAN.md`: freezes the FIT-only calibration-size
  sensitivity design (30/45/60/75/90 issues, 200 repository-stratified
  replicates at every non-full size) and forbids using it for controller or
  threshold selection.
- `LCPL_CALIBRATION_PIPELINE.md` and `calibration/pipeline.py`: the implemented,
  stratum-separated FIT/DEV calibration, grouped value fitting, frozen-grid
  controller selection, and sealed fail-closed receipts. The module has no
  TEST mode and does not run models.
- `BENCHMARK_STRATEGY.md`: explains the mechanism and end-to-end benchmark
  tiers and what cannot count as paper evidence.
- `models/`: pinned local MLX checkpoints and download receipts.
- `runs/`: append-only trajectory and counterfactual-branch records.
- `calibration/`: per-model FIT references, out-of-fold predictions, and frozen
  DEV thresholds.
- `analysis/`: TEST analyses generated only after a freeze receipt exists.
- `tests/`: unit and integration tests for metrics and the live policy hook.
- `branch_runner.py`: creates sealed check/no-check continuations from exact
  cloned pre-action prefixes. The PolicyAgent side receives no protected test
  command, label, patch, or self-reported outcome.
- `counterfactual_runner.py` and `COUNTERFACTUAL_RUNNER.md`: verified
  checkpoint-to-`PrefixState` replay, the concrete MLX/PolicyAgent continuation
  adapter, protected post-inference scoring, reusable commands, and the honest
  Gemma-1B engineering-smoke gate result.
- `protected_evaluation.py`: freezes private evaluator commands/material,
  qualifies public/base/gold execution in isolated clones, and scores final
  candidates only after inference. It records exact resolution plus F2P
  progress and P2P regressions, with logs and input hashes.
- `qualify_protected_tasks.py`: sequential qualification CLI for Django/SymPy
  engineering smoke and, after explicit review, FIT/DEV. Private receipts and
  logs go under `protected_evaluator/`; actor-facing files under
  `manifests/evaluator_handles/` contain only opaque IDs and receipt hashes.
- `decision_menu_harness.py` and `decision_menu_evaluation.py`: actor/private
  halves of the LCPL engineering smoke. Public A--E menus and native logits are
  produced before a private post-inference localization score is opened.
- `RANK_MATCHED_ARTIFACTS.md`: exact commands, paths, counts, and SHA-256
  receipts for the separately materialized strict rank-matched FIT/DEV stratum
  and its full pre-inference leakage/reconstruction audit.
- `fetch_v2_sources.py`: hash-bound FIT/DEV-only source materialization. It
  cannot select TEST or reserve rows.
- `clean_source_catalog.py` and `CLEAN_SOURCE_RESTORATION.md`: read-only audit,
  safe non-destructive archive rematerialization, and one sealed owner-read-only
  source catalog for all 160 current FIT/DEV IDs. Formal LCPL construction uses
  only this catalog; contaminated runtime caches are not fallback inputs.

Model weights, source code, calibration artifacts, and results remain under
this project tree so the experiment can be rerun without a hosted inference
service. Generation uses MLX/MLX-LM on Apple Metal; repository execution,
protected evaluation, fitting, and bootstrap analysis use the local CPUs.

The protected evaluator is a native macOS sandbox adapter, not the official
Docker SWE-bench harness. A repository becomes evidence-eligible only after
its own public/base/gold qualification receipt passes; setup failures and
unsupported binary or mode-only candidate changes remain explicit exclusions.

FIT/DEV qualification is guarded by `--allow-fit-dev-after-review`; TEST is not
accepted by the CLI. Failed attempts are append-only. If the protocol or other
frozen input changes, `--new-freeze-generation` creates a content-addressed
generation rather than overwriting or silently reusing the earlier receipt.

## Evidence boundary

The previous offline results are diagnostics only. Their token CDFs,
thresholds, task labels, and outcome estimates cannot be reused as calibration
or evidence for this live study. The old native-agent tasks may be used for
engineering smoke tests, but not silently promoted to untouched TEST evidence.
