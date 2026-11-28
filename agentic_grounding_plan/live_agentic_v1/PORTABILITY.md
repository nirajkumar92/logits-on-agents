# Portability and deletion boundary

## Self-contained formal study

The canonical LCPL FIT/DEV/TEST study is contained in this directory:

- all five pinned local checkpoints are in `models/` (approximately 15 GB);
- the frozen source catalog and source trees are in `clean_source_cache_v2/`
  (approximately 6.3 GB);
- actor-safe manifests and protected evaluator labels are under `manifests/`
  and `protected_evaluator/`;
- executable study code is split across `core/`, `models/`, `harness/`,
  `data/`, `runtime/`, `calibration/`, `test_protocol/`, `evaluation/`, and
  `analysis/`;
- preregistered method and analysis specifications are under `protocols/`;
- exact Python package versions and a bootstrap script are under
  `environment/` and `scripts/`;
- formal outputs remain under versioned subdirectories of `runs/`,
  `calibration/`, `protected_evaluator/`, and `analysis_outputs/`.

Importing the formal runner does not import the legacy full-agent episode
runner, `live_harness`, or `minisweagent`. The formal runtime receipt hashes
only files inside this directory.

## Intentional exceptions

1. The paper source and compiled paper stay at the workspace root as
   `ces_agentic_study.tex` and `ces_agentic_study.pdf`, because the existing
   editor document must be updated in place.
2. The currently validated interpreter is
   `../pilot/.venv/bin/python`. It is an environment, not study source or model
   data. `environment/requirements.lock` and `scripts/bootstrap_environment.sh`
   allow it to be recreated as `.venv/` inside this directory.
3. Rebuilding benchmark allocations from the original raw SWE-bench metadata,
   or running the optional full-repair agent tier, still uses legacy material
   in `../study/`. Replaying the already frozen LCPL catalog does not.
4. The original CES PDF and historical studies remain provenance inputs; they
   are not runtime dependencies of the formal LCPL experiment.

## Safe deletion rule

Do not delete sibling folders yet. The active runs still use the validated
`../pilot/.venv`, and the final paper has not yet passed a clean replay audit.
After the new local environment is created, every formal artifact is sealed,
and the paper/PDF are compiled, a dependency audit can mark sibling experiment
folders as archival or deletable. Generated `__pycache__/`, `.DS_Store`, and
temporary logs are never scientific inputs and may be removed at that stage.

No deletion is performed automatically by this study code.
