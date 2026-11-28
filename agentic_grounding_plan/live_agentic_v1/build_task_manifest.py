#!/usr/bin/env python3
"""Build the outcome-blind task registry for the live agent study.

This module reads only public SWE-bench Lite metadata and the two prior-study
task manifests.  It never reads trajectories, labels, detector scores, model
outputs, gold patches, hidden tests, or evaluator outcomes.  The emitted TEST
lock intentionally omits issue text and every private evaluator field.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
DEFAULT_METADATA = STUDY / "benchmark_data" / "swe_bench_lite_test.json"
DEFAULT_NATIVE = STUDY / "benchmark_data" / "actor_tasks.json"
DEFAULT_NATIVE_CANDIDATES = STUDY / "benchmark_data" / "swebench_manifest.json"
DEFAULT_REPORT = STUDY / "recalibration_v2" / "candidate_manifest.json"
DEFAULT_QUALIFICATION = STUDY / "recalibration_v2" / "qualification_manifest.json"
DEFAULT_OUTPUT = HERE / "manifests" / "task_manifest.json"

SCHEMA_VERSION = 1
SPLIT_SALT = "live-logit-control-v1-task-registry-20261122"

# Formal TEST has an in-family version-shift component and a repository-shift
# component.  Quotas were fixed before any Gemma/Mistral live outcome existed.
TEST_ID_REPO_QUOTAS = {
    "django/django": 15,
    "sympy/sympy": 15,
}
TEST_OOD_REPO_QUOTAS = {
    "matplotlib/matplotlib": 8,
    "scikit-learn/scikit-learn": 6,
    "pytest-dev/pytest": 6,
    "sphinx-doc/sphinx": 5,
    "astropy/astropy": 4,
    "psf/requests": 3,
    "pylint-dev/pylint": 3,
    "pydata/xarray": 3,
    "mwaskom/seaborn": 2,
}

PRIVATE_FIELDS = {
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "hints_text",
}


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def object_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selection_hash(role: str, row: Mapping[str, object]) -> str:
    material = "|".join(
        (
            SPLIT_SALT,
            role,
            str(row["repo"]),
            str(row["version"]),
            str(row["instance_id"]),
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()


def _version_key(version: str) -> tuple:
    """Stable numeric-first version ordering, without assuming valid PEP 440."""
    fields = []
    for part in version.replace("-", ".").split("."):
        fields.append((0, int(part)) if part.isdigit() else (1, part))
    return tuple(fields)


def allocate_version_quotas(
    rows: Iterable[Mapping[str, object]], target: int, *, repo: str, role: str
) -> dict[str, int]:
    """Allocate a repository quota across versions before choosing task IDs.

    Every version receives one slot when the quota permits.  Remaining slots
    use largest-remainder proportional allocation over remaining capacity;
    deterministic hashes break exact ties.  If there are more versions than
    slots, version strata themselves are chosen by the same fixed salt.
    """
    capacities = Counter(str(row["version"]) for row in rows)
    if target < 0 or target > sum(capacities.values()):
        raise ValueError(f"Invalid quota {target} for {repo}: capacity {sum(capacities.values())}")
    if not target:
        return {version: 0 for version in capacities}
    versions = sorted(capacities, key=_version_key)
    allocation = {version: 0 for version in versions}
    if target >= len(versions):
        for version in versions:
            allocation[version] = 1
    else:
        ranked = sorted(
            versions,
            key=lambda version: hashlib.sha256(
                f"{SPLIT_SALT}|{role}|version|{repo}|{version}".encode()
            ).hexdigest(),
        )
        for version in ranked[:target]:
            allocation[version] = 1
        return allocation

    remaining = target - sum(allocation.values())
    while remaining:
        residual = {v: capacities[v] - allocation[v] for v in versions}
        total_residual = sum(residual.values())
        if not total_residual:
            raise AssertionError("Version quota allocation exhausted capacity")
        ideal = {v: remaining * residual[v] / total_residual for v in versions}
        floors = {v: min(residual[v], int(ideal[v])) for v in versions}
        floor_total = sum(floors.values())
        for version, count in floors.items():
            allocation[version] += count
        remaining -= floor_total
        if not remaining:
            break
        candidates = [v for v in versions if allocation[v] < capacities[v]]
        candidates.sort(
            key=lambda version: (
                -(ideal[version] - int(ideal[version])),
                hashlib.sha256(
                    f"{SPLIT_SALT}|{role}|remainder|{repo}|{version}".encode()
                ).hexdigest(),
            )
        )
        for version in candidates[:remaining]:
            allocation[version] += 1
        remaining = target - sum(allocation.values())
    if sum(allocation.values()) != target:
        raise AssertionError("Version quotas do not sum to repository target")
    if any(allocation[v] > capacities[v] for v in versions):
        raise AssertionError("Version quota exceeds capacity")
    return allocation


def _source_lookup(instance_id: str) -> tuple[bool, str | None]:
    roots = (
        STUDY / "benchmark_data" / "sources",
        STUDY / "recalibration_v2" / "sources",
    )
    for root in roots:
        candidate = root / instance_id
        if candidate.is_dir():
            return True, str(candidate.resolve())
    return False, None


def _public_row(row: Mapping[str, object], *, role: str) -> dict:
    forbidden = PRIVATE_FIELDS.intersection(row)
    # The input row can contain private fields; the returned record cannot.
    record = {
        "task_id": str(row["instance_id"]),
        "repo": str(row["repo"]),
        "version": str(row["version"]),
        "base_commit": str(row["base_commit"]),
        "source_archive_url": "https://codeload.github.com/{}/tar.gz/{}".format(
            row["repo"], row["base_commit"]
        ),
        "selection_hash": selection_hash(role, row),
        "public_problem_sha256": hashlib.sha256(str(row["problem_statement"]).encode()).hexdigest(),
        "public_row_sha256": object_sha256(
            {
                "instance_id": row["instance_id"],
                "repo": row["repo"],
                "version": row["version"],
                "base_commit": row["base_commit"],
                "problem_statement": row["problem_statement"],
            }
        ),
    }
    if forbidden and PRIVATE_FIELDS.intersection(record):
        raise AssertionError("Private evaluator field leaked into public task record")
    return record


def _select_test_partition(
    available: list[dict], repo_quotas: Mapping[str, int], *, role: str
) -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for row in available:
        by_repo[row["repo"]].append(row)
    primary: list[dict] = []
    reserves: list[dict] = []
    allocations: dict[str, dict[str, int]] = {}
    for repo, quota in sorted(repo_quotas.items()):
        candidates = by_repo.get(repo, [])
        if len(candidates) < quota:
            raise ValueError(f"Fresh TEST quota {quota} exceeds {repo} capacity {len(candidates)}")
        version_quotas = allocate_version_quotas(candidates, quota, repo=repo, role=role)
        allocations[repo] = version_quotas
        chosen_ids: set[str] = set()
        for version, version_quota in sorted(version_quotas.items(), key=lambda x: _version_key(x[0])):
            stratum = [row for row in candidates if str(row["version"]) == version]
            stratum.sort(key=lambda row: selection_hash(role, row))
            for row in stratum[:version_quota]:
                record = _public_row(row, role=role)
                record.update(
                    partition=role,
                    primary=True,
                    qualification_status="not_attempted",
                )
                primary.append(record)
                chosen_ids.add(row["instance_id"])
        # Reserves are locked now. Qualification may activate them only in this
        # order, first within the failed task's version and then within repo.
        repo_reserves = [row for row in candidates if row["instance_id"] not in chosen_ids]
        repo_reserves.sort(
            key=lambda row: (
                _version_key(str(row["version"])), selection_hash(role + "-reserve", row)
            )
        )
        for rank, row in enumerate(repo_reserves, start=1):
            record = _public_row(row, role=role + "-reserve")
            record.update(
                partition=role,
                primary=False,
                reserve_rank_within_repo=rank,
                qualification_status="not_attempted",
            )
            reserves.append(record)
    primary.sort(key=lambda x: (x["repo"], _version_key(x["version"]), x["selection_hash"]))
    reserves.sort(key=lambda x: (x["repo"], x["reserve_rank_within_repo"]))
    return primary, reserves, allocations


def test_lock_projection(entry: Mapping[str, object]) -> dict:
    """Return only immutable selection identity, excluding qualification state."""
    keys = (
        "task_id",
        "repo",
        "version",
        "base_commit",
        "source_archive_url",
        "selection_hash",
        "public_problem_sha256",
        "public_row_sha256",
        "partition",
        "primary",
        "reserve_rank_within_repo",
    )
    return {key: entry[key] for key in keys if key in entry}


# This is a manifest helper retained under its frozen public name, not a
# pytest test function.  Importing it into test_task_manifest.py must not make
# pytest attempt to inject an ``entry`` fixture.
test_lock_projection.__test__ = False


def build_manifest(
    metadata_path: Path = DEFAULT_METADATA,
    native_path: Path = DEFAULT_NATIVE,
    native_candidates_path: Path = DEFAULT_NATIVE_CANDIDATES,
    report_path: Path = DEFAULT_REPORT,
    qualification_path: Path = DEFAULT_QUALIFICATION,
) -> dict:
    rows = json.loads(metadata_path.read_text())
    native = json.loads(native_path.read_text())
    native_candidates = json.loads(native_candidates_path.read_text())["tasks"]
    report_payload = json.loads(report_path.read_text())
    report = report_payload["candidates"]
    qualification_payload = json.loads(qualification_path.read_text())
    qualification_by_id = {task["instance_id"]: task for task in qualification_payload["tasks"]}

    if len(rows) != 300 or len({row["instance_id"] for row in rows}) != 300:
        raise ValueError("Expected exactly 300 unique SWE-bench Lite test rows")
    row_by_id = {row["instance_id"]: row for row in rows}
    native_ids = {task["instance_id"] for task in native}
    native_candidate_ids = {task["task_id"] for task in native_candidates}
    report_ids = {task["instance_id"] for task in report}
    if not native_ids.issubset(native_candidate_ids):
        raise ValueError("Qualified native tasks are absent from its candidate manifest")
    if native_candidate_ids & report_ids:
        raise ValueError("Prior native and report task sets unexpectedly overlap")
    prior_ids = native_candidate_ids | report_ids
    if not prior_ids.issubset(row_by_id):
        raise ValueError("Prior task is absent from frozen SWE-bench metadata")

    smoke = []
    native_by_id = {task["instance_id"]: task for task in native}
    for task_id in sorted(native_ids):
        row = row_by_id[task_id]
        available, source_path = _source_lookup(task_id)
        record = _public_row(row, role="engineering_smoke")
        record.update(
            partition="engineering_smoke",
            prior_use="completed_native_agent_study",
            source_available=available,
            source_path=source_path,
            live_repair_qualified=bool(
                native_by_id[task_id].get("qualified")
                and native_by_id[task_id].get("sandbox_qualified")
            ),
            formal_evidence_eligible=False,
        )
        smoke.append(record)

    native_exclusions = []
    for task_id in sorted(native_candidate_ids - native_ids):
        row = row_by_id[task_id]
        available, source_path = _source_lookup(task_id)
        record = _public_row(row, role="prior_native_exclusion")
        record.update(
            partition="prior_native_exclusion",
            prior_use="native_study_candidate_excluded_before_model_inference",
            source_available=available,
            source_path=source_path,
            live_repair_qualified=False,
            formal_evidence_eligible=False,
        )
        native_exclusions.append(record)

    # All prior report tasks are confined to FIT/DEV. Re-splitting them cannot
    # create a fresh TEST set, but live outcomes for the new models do not yet
    # exist and the deterministic grouping gives a reusable calibration pool.
    fit, dev = [], []
    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for task in report:
        by_group[(task["repo"], str(task["version"]))].append(row_by_id[task["instance_id"]])
    fit_dev_allocations = []
    for (repo, version), group in sorted(by_group.items()):
        group.sort(key=lambda row: selection_hash("fit-dev", row))
        fit_count = (2 * len(group) + 1) // 3
        fit_dev_allocations.append(
            {"repo": repo, "version": version, "fit": fit_count, "dev": len(group) - fit_count}
        )
        for index, row in enumerate(group):
            partition = "fit" if index < fit_count else "dev"
            available, source_path = _source_lookup(row["instance_id"])
            qualified = qualification_by_id.get(row["instance_id"], {})
            record = _public_row(row, role=partition)
            record.update(
                partition=partition,
                prior_use="completed_detached_report_study",
                source_available=available,
                source_path=source_path,
                public_runtime_qualified=bool(qualified.get("report_runtime_qualified")),
                live_repair_qualified=False,
                required_next_status="protected_repair_preflight_not_run",
            )
            (fit if partition == "fit" else dev).append(record)

    fresh = [row for row in rows if row["instance_id"] not in prior_ids]
    test_id_pool = [row for row in fresh if row["repo"] in TEST_ID_REPO_QUOTAS]
    test_ood_pool = [row for row in fresh if row["repo"] in TEST_OOD_REPO_QUOTAS]
    test_id, test_id_reserves, id_allocations = _select_test_partition(
        test_id_pool, TEST_ID_REPO_QUOTAS, role="test_id"
    )
    test_ood, test_ood_reserves, ood_allocations = _select_test_partition(
        test_ood_pool, TEST_OOD_REPO_QUOTAS, role="test_ood"
    )

    for record in test_id + test_ood + test_id_reserves + test_ood_reserves:
        available, source_path = _source_lookup(record["task_id"])
        record.update(
            prior_use="none",
            source_available=available,
            source_path=source_path,
            formal_evidence_eligible=False,
            required_next_status="source_and_protected_repair_preflight_not_run",
        )

    primary_test = test_id + test_ood
    reserve_test = test_id_reserves + test_ood_reserves
    partitions = {
        "engineering_smoke": smoke,
        "prior_native_exclusions": native_exclusions,
        "fit": sorted(fit, key=lambda x: (x["repo"], x["version"], x["selection_hash"])),
        "dev": sorted(dev, key=lambda x: (x["repo"], x["version"], x["selection_hash"])),
        "test_id_locked": test_id,
        "test_ood_locked": test_ood,
        "test_reserves_locked": reserve_test,
    }

    all_primary_ids = {
        entry["task_id"]
        for name, entries in partitions.items()
        if name != "test_reserves_locked"
        for entry in entries
    }
    if len(all_primary_ids) != sum(
        len(entries) for name, entries in partitions.items() if name != "test_reserves_locked"
    ):
        raise AssertionError("Primary partitions overlap")
    primary_test_ids = {entry["task_id"] for entry in primary_test}
    if primary_test_ids & prior_ids:
        raise AssertionError("Fresh TEST overlaps a prior study")
    if {entry["task_id"] for entry in reserve_test} & prior_ids:
        raise AssertionError("Fresh TEST reserves overlap a prior study")

    test_lock_payload = {
        "salt": SPLIT_SALT,
        "activation_rule": (
            "Infrastructure qualification only. Keep every qualified primary. "
            "For a failed primary, activate the first qualified reserve in the same "
            "repo/version by reserve selection hash; if exhausted, use the first "
            "qualified reserve in the same repo; otherwise retain a shortfall. Never "
            "replace based on model output, score, or task difficulty."
        ),
        # Qualification status, local paths, and source availability are mutable
        # infrastructure facts and therefore excluded from this selection lock.
        "primary": [test_lock_projection(entry) for entry in primary_test],
        "reserves": [test_lock_projection(entry) for entry in reserve_test],
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_family": "live-logit-control-v1",
        "status": "CANDIDATES_LOCKED_TEST_UNQUALIFIED",
        "created_from_public_metadata_only": True,
        "outcome_blindness": (
            "Builder reads only frozen public metadata and prior task membership/qualification "
            "manifests; it does not read trajectories, model outputs, labels, scores, patches, "
            "hidden tests, or evaluation outcomes."
        ),
        "input_receipts": {
            "metadata_path": str(metadata_path.resolve()),
            "metadata_sha256": file_sha256(metadata_path),
            "native_prior_manifest_path": str(native_path.resolve()),
            "native_prior_manifest_sha256": file_sha256(native_path),
            "native_candidate_manifest_path": str(native_candidates_path.resolve()),
            "native_candidate_manifest_sha256": file_sha256(native_candidates_path),
            "report_prior_manifest_path": str(report_path.resolve()),
            "report_prior_manifest_sha256": file_sha256(report_path),
            "report_qualification_manifest_sha256": file_sha256(qualification_path),
        },
        "selection": {
            "salt": SPLIT_SALT,
            "prior_native_candidate_count": len(native_candidate_ids),
            "prior_native_smoke_count": len(native_ids),
            "prior_native_infrastructure_exclusion_count": len(native_candidate_ids - native_ids),
            "prior_report_count": len(report_ids),
            "fresh_metadata_count": len(fresh),
            "fit_dev_group_allocations": fit_dev_allocations,
            "test_id_repo_quotas": TEST_ID_REPO_QUOTAS,
            "test_id_version_allocations": id_allocations,
            "test_ood_repo_quotas": TEST_OOD_REPO_QUOTAS,
            "test_ood_version_allocations": ood_allocations,
        },
        "counts": {name: len(entries) for name, entries in partitions.items()},
        "repo_counts": {
            name: dict(sorted(Counter(entry["repo"] for entry in entries).items()))
            for name, entries in partitions.items()
        },
        "adequacy": {
            "smoke": "adequate_for_engineering_only",
            "fit_dev": (
                "60 sources and public runtimes exist, but none has yet passed the protected "
                "repair preflight required for live counterfactual utility. Independent task "
                "counts are 40 FIT and 20 DEV; checkpoint/token counts must not be treated as "
                "independent calibration samples."
            ),
            "test": (
                "70 primary tasks are outcome-fresh and repository-diverse, but currently "
                "unqualified. The procedural lock is not access control because the source "
                "metadata file is local; scientific validity depends on respecting the freeze."
            ),
        },
        "qualification_next_steps": [
            "Download each locked source archive at its exact base commit and record SHA256.",
            "Create version-pinned runtimes without editing repository implementations or tests.",
            "Run original public tests, exact protected FAIL_TO_PASS tests on base, and the same protected scope after the official gold patch.",
            "Repeat preflight inside the identical actor sandbox; exclude collection/setup failures, empty suites, and timeouts under a frozen infrastructure-only rule.",
            "Activate only the preordered same-version/same-repo reserves stated in the TEST lock; preserve every failure and shortfall.",
            "Issue a qualification receipt, then a protocol/code/model hash freeze receipt before materializing TEST issue text for inference.",
        ],
        "partitions": partitions,
        "test_lock_sha256": object_sha256(test_lock_payload),
        "test_primary_ids_sha256": object_sha256(sorted(primary_test_ids)),
    }
    manifest["artifact_sha256"] = object_sha256(manifest)
    return manifest


def validate_manifest(manifest: Mapping[str, object]) -> None:
    payload = dict(manifest)
    claimed = payload.pop("artifact_sha256")
    if object_sha256(payload) != claimed:
        raise ValueError("Manifest artifact hash mismatch")
    partitions = manifest["partitions"]
    expected = {
        "engineering_smoke": 22,
        "prior_native_exclusions": 2,
        "fit": 40,
        "dev": 20,
        "test_id_locked": 30,
        "test_ood_locked": 40,
    }
    for name, count in expected.items():
        if len(partitions[name]) != count:
            raise ValueError(f"Unexpected {name} count")
    formal = [
        entry
        for name in ("fit", "dev", "test_id_locked", "test_ood_locked")
        for entry in partitions[name]
    ]
    if len({entry["task_id"] for entry in formal}) != len(formal):
        raise ValueError("Formal partitions overlap")
    for name in ("test_id_locked", "test_ood_locked", "test_reserves_locked"):
        for entry in partitions[name]:
            if PRIVATE_FIELDS.intersection(entry) or "problem_statement" in entry:
                raise ValueError("TEST lock leaks issue/evaluator contents")


def save_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="validate existing output instead of rewriting")
    args = parser.parse_args()
    if args.check:
        manifest = json.loads(args.output.read_text())
        validate_manifest(manifest)
    else:
        manifest = build_manifest()
        validate_manifest(manifest)
        save_manifest(args.output, manifest)
    print(
        json.dumps(
            {
                "path": str(args.output.resolve()),
                "status": manifest["status"],
                "counts": manifest["counts"],
                "artifact_sha256": manifest["artifact_sha256"],
                "test_lock_sha256": manifest["test_lock_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
