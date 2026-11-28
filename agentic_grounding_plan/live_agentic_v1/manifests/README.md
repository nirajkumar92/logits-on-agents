# Task-registry status

## Current v2 amendment

`task_manifest_v2.json` is the current outcome-blind allocation for the
five-model study: 100 FIT, 60 DEV, the same 70 locked primary TEST IDs, and 46
infrastructure reserves. Its design rationale, calibration-size diagnostics,
and immutable v1 receipts are in `V2_ALLOCATION.md`. Source acquisition is
specified by `../SOURCE_FETCHING.md` and is structurally restricted to FIT/DEV.

The v1 registry and the remainder of this file are retained unchanged as the
historical allocation receipt; v2 does not rewrite it.

### V2 TEST terminology correction

The v2 FIT/DEV expansion includes issues from every repository represented in
the legacy partition named `test_ood_locked`.  Consequently, that stored name
no longer denotes repository-level out-of-distribution evaluation for the v2
study.  Its 40 unchanged task IDs are treated as a **held-out
multi-repository TEST stratum**.  The v2 LCPL study makes no repo-OOD or unseen-
repository claim.  The historical key is retained only to preserve manifest
and TEST-lock hashes.

## Historical v1 registry

The registry is outcome-blind and reproducible from local public SWE-bench Lite
metadata. Its current status is `CANDIDATES_LOCKED_TEST_UNQUALIFIED`.

## Partitions

| Partition | Tasks | Prior use | Current use |
|---|---:|---|---|
| engineering smoke | 22 | completed native Qwen/Smol study | parser, adapter, sandbox, and competence checks only |
| prior native exclusions | 2 | selected, then excluded for infrastructure before model inference | excluded from every new evidential partition |
| FIT | 40 | detached-report study only | live counterfactual calibration after repair qualification |
| DEV | 20 | detached-report study only | policy/threshold selection after repair qualification |
| locked TEST-ID | 30 | none | fresh Django/SymPy version-shift evaluation |
| locked TEST-OOD | 40 | none | fresh nine-repository evaluation |
| locked reserves | 146 | none | infrastructure-only replacement queue |

All 60 FIT/DEV source trees and public package runtimes already exist, but they
were qualified only for report collection. None has yet passed the protected
base/gold repair preflight needed to define live trajectory utility. This pool
is adequate to begin calibration engineering (40 independent FIT issues and 20
DEV issues), but it is not yet an eligible experiment. Checkpoints, turns, and
tokens do not increase the independent-task count.

The 70 primary TEST tasks exclude every issue used by either earlier study.
They cover 30 in-family tasks and 40 tasks across Astropy, Matplotlib, Seaborn,
Requests, Xarray, Pylint, pytest, scikit-learn, and Sphinx. Only one selected
OOD source tree happens to be local; source availability is not a selection
criterion. The local metadata file remains readable, so this is a procedural
scientific lock rather than an access-control boundary.

## Locked replacement rule

Keep every infrastructure-qualified primary. For a primary that fails the
frozen repair preflight, activate the first qualified reserve in the same
repository and version. If that stratum is exhausted, use the first qualified
reserve in the same repository. If the repository is exhausted, report a
shortfall. Model output, uncertainty, apparent difficulty, and success may
never affect replacement.

## Required next qualification

1. Download the exact base-commit source archives and retain their SHA256s.
2. Create version-pinned runtimes without modifying implementations or tests.
3. Run nonempty original public tests, protected FAIL_TO_PASS tests on base,
   and the same protected scope after the official gold patch.
4. Repeat all three checks inside the identical actor sandbox.
5. Preserve every setup, collection, timeout, and compatibility exclusion.
6. Apply only the locked reserve rule, then issue a qualification receipt.
7. Freeze code, model, prompt, utility, and analysis hashes before any TEST
   issue text is materialized for inference.

Registry and TEST-lock hashes are printed by `build_task_manifest.py --check`.
