# Strict rank-matched LCPL artifact receipt

Status: **materialized and integrity-audited before model inference**
Date: 2026-11-22
Construction: `private_gold_conditioned_strict_production_rank_type_matched_v1`

This is the separate powered controlled-choice stratum. It is explicitly
gold-conditioned and must never be pooled with the outcome-blind public-top-5
stratum.

## Frozen inputs and coverage

- Clean-source catalog:
  `clean_source_cache_v2/catalog.json`
  - artifact SHA-256: `ac30c90d17121e7370043604a9fc64350d309103197dedc5a574df7bbd1721f7`
  - file SHA-256: `5acd11280e4a275bfbb28ba22b36923320cbd4a52f0e4e226f021e59cfb04f7b`
- Pre-model coverage audit:
  `manifests/lcpl_rank_matched_coverage_audit_v1.json`
  - artifact SHA-256: `8ab4c49fe64d2f30af3a42d1caf16139ba7bc640f14cc7ebc1eaffd20b5b90ee`
  - file SHA-256: `3462537cc81a525c6ecf8854903a285b8852d1ced7738240144f5f00233db129`
  - eligible: 90/100 FIT, 58/60 DEV; all 12 exclusions have gold rank above 50

## Materialized artifacts

Construction command, from the workspace root:

```sh
agentic_grounding_plan/pilot/.venv/bin/python -m agentic_grounding_plan.live_agentic_v1.lcpl_formal_builder --allow-private-build --construction rank_matched
```

- Public menu root: `manifests/lcpl_fit_dev_rank_matched_v1/` (148 sealed menus)
- Public catalog: `manifests/lcpl_fit_dev_rank_matched_catalog_v1.json`
  - artifact SHA-256: `41f0903ad15245a8055533453e57dc8510f4ebe4bda78f73c35a2c67dda79d15`
  - file SHA-256: `90fd4522e4e2d61c8786199c33b76196df71e677d13d4fdeaef95e54534aa115`
- Evaluator-private root: `protected_evaluator/lcpl_fit_dev_rank_matched_v1/`
  - private build-summary artifact SHA-256:
    `d9b8b7d39f1a49dafb5a59899025f5426be63812bc3591db6e1ce1273ce23cce`
  - private salt-receipt artifact SHA-256:
    `c8e8d33f3f6cc60f18deb9f53a854de75df575dc636eafc86bc358b41a7ad581`
  - 160 task directories: 148 labels/diagnostics and 12 pre-model failures

The public catalog contains no private-label artifact hash. It binds every
public menu file/artifact hash, clean-source receipt, task split, construction
stratum, and source snapshot. Private labels remain only in the mode-0700
evaluator tree; private JSON files are mode 0600.

## Independent reconstruction and leakage audit

Audit command:

```sh
agentic_grounding_plan/pilot/.venv/bin/python -m agentic_grounding_plan.live_agentic_v1.lcpl_rank_matched_integrity_audit --allow-private-audit
```

Output: `manifests/lcpl_rank_matched_integrity_audit_v1.json`

- artifact SHA-256: `561c7ac632dc5351be829cd80eb20f99be68479ab64c9a950f873ed84c8011aa`
- file SHA-256: `682fd9b5c37de0a462d8a2dcdd5ee5d0a1980211b49a2a00f4bbc152704201a4`
- 148/148 menus reconstructed exactly from the public lexical ranking, frozen
  rank/type rule, and evaluator-private salts
- 148/148 diagnostic commitments and symmetric per-candidate rows verified
- 12/12 exclusions verified as pre-model rank-cap failures
- zero private keys in the public catalog, zero TEST/reserve items, zero
  unindexed public menus, zero permission failures, and no model output

Regression command and result:

```sh
agentic_grounding_plan/pilot/.venv/bin/python -m unittest agentic_grounding_plan.live_agentic_v1.test_decision_menu_harness agentic_grounding_plan.live_agentic_v1.test_lcpl_formal agentic_grounding_plan.live_agentic_v1.test_clean_source_catalog agentic_grounding_plan.live_agentic_v1.test_mlx_adapter
```

Result: 52 tests passed.

## Formal actor command

The catalog path selects and seals the construction stratum in run identity.
For each model key (`gemma2-2b`, `gemma3-1b`, `gemma3-4b`, `ministral3-3b`,
or `mistral7b`) and split (`fit` then `dev`), run:

```sh
agentic_grounding_plan/pilot/.venv/bin/python -m agentic_grounding_plan.live_agentic_v1.lcpl_formal_runner --model MODEL_KEY --split SPLIT --catalog agentic_grounding_plan/live_agentic_v1/manifests/lcpl_fit_dev_rank_matched_catalog_v1.json --resume
```

Private evaluation is a separate post-inference step and must point to
`protected_evaluator/lcpl_fit_dev_rank_matched_v1/`. No TEST command is
authorized at this stage.
