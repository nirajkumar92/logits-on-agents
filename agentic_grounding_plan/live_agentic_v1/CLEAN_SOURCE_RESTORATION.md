# Pristine FIT/DEV source restoration

LCPL construction must never read a repository tree that a prior test or
qualification run may have modified.  The frozen v2 allocation contains 160
authorized FIT/DEV task IDs (100 FIT and 60 DEV), backed by 100 v2 archives and
60 inherited v1 archives.  TEST and reserve IDs are structurally excluded.

## Read-only audit

The audit in `source_integrity_audit_20261122.json` verified every local archive
and original receipt without modifying a source tree.  Its sealed artifact hash
is `21ed0ee1f43e8e9c41c65570b9b8c7cb3a098ca3827eada76106ee02e7643fa8`.
It found no missing sources, but 96 of 160 existing trees contained both
`__pycache__` and `.pyc` products and no longer matched their original v2 tree
receipts.  Existing source caches therefore remain historical runtime products;
they are not formal LCPL inputs.

## Restoration contract

`clean_source_catalog.py` is the only restoration entry point.  It:

- accepts only the current frozen v2 FIT/DEV identities;
- revalidates the v1 and v2 manifest seals, original receipt identities, and
  local archive sizes and SHA-256 digests;
- safely extracts archives without `tar.extractall`, path traversal, external
  links, device nodes, or in-place rollback;
- refuses an existing destination and never modifies either original cache;
- checks each v2 extraction against its original clean-tree hash;
- makes the published root, source container, directories, regular files, and
  catalog owner-read-only (retaining executable bits where required); and
- emits one sealed catalog binding partition, identity, clean tree, archive,
  original receipt, extractor implementation, and an explicit empty
  TEST/reserve intersection.

The formal destination is
`clean_source_cache_v2/catalog.json`.  `lcpl_formal_builder.py` validates that
catalog and resolves source paths exclusively through it.  The legacy v1
`source_path` field and the contaminated v2 cache are never fallback paths.

## Engineering smoke

One contaminated DEV source, `psf__requests-2148`, was rematerialized into
`clean_source_smoke/psf__requests-2148` before enabling a full run.  Its sealed
non-formal smoke receipt has artifact hash
`16da1d23d7287eb3adc49ccd9ae8cd2d44b3c84731516a12e73392dd68d7f914`.
The fresh tree hash
`49477801e92e6d38be48d9f7864c97f184a76e87efa15906158b803e57f43671`
exactly matches the original clean receipt; it contains no bytecode products
and is owner-read-only.  The receipt is explicitly not a formal catalog.

## Commands

Read-only audit (the output path must not already exist):

```bash
python -m agentic_grounding_plan.live_agentic_v1.clean_source_catalog \
  --mode audit --audit-output /path/to/new-audit.json
```

Single-task engineering smoke (the destination must not already exist):

```bash
python -m agentic_grounding_plan.live_agentic_v1.clean_source_catalog \
  --mode smoke --task-id psf__requests-2148 \
  --destination-root /path/to/new-smoke-root
```

Full formal materialization is intentionally a distinct operation and should
run only after code/menu convergence and review:

```bash
python -m agentic_grounding_plan.live_agentic_v1.clean_source_catalog \
  --mode materialize
```

Verify an already published catalog and every bound archive/source/receipt:

```bash
python -m agentic_grounding_plan.live_agentic_v1.clean_source_catalog \
  --mode verify
```

As of this document's freeze, the full 160-task formal materialization has not
been launched.
