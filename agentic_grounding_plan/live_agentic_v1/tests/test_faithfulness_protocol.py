from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.core.artifacts import write_sealed
from agentic_grounding_plan.live_agentic_v1.faithfulness.protocol import (
    FAITHFUL_LABEL_SCHEMA,
    JUDGMENT_SCHEMA,
    PACKET_KEY_SCHEMA,
    PACKET_SCHEMA,
    PATH_ORACLE_SCHEMA,
    FaithfulnessProtocolError,
    compile_faithfulness_labels,
    resolve_note_candidate_path,
)


class FaithfulnessCompilationTests(unittest.TestCase):
    def test_public_path_resolution_is_exact_or_unambiguous(self):
        candidates = ["sympy/printing/latex.py", "sympy/core/power.py"]
        self.assertEqual(
            resolve_note_candidate_path("`sympy/printing/latex.py`", candidates)[0],
            "sympy/printing/latex.py",
        )
        self.assertEqual(
            resolve_note_candidate_path("Modify latex.py", candidates)[0],
            "sympy/printing/latex.py",
        )
        self.assertEqual(
            resolve_note_candidate_path("The sympy.core.power module", candidates)[0],
            "sympy/core/power.py",
        )
        self.assertIsNone(
            resolve_note_candidate_path("Modify other/place/latex.py", candidates)[0]
        )

    def _artifacts(self, root: Path) -> tuple[Path, Path, Path, Path]:
        packet_path = root / "packet.json"
        packet = write_sealed(
            packet_path,
            {
                "schema_version": PACKET_SCHEMA,
                "model_key": "gemma-test",
                "regime_sha256": "a" * 64,
                "menu_construction_stratum": "stratum-test",
                "label_definition": {"target": "factual faithfulness"},
                "items": [
                    {"annotation_id": "x", "public_issue": "p", "candidate_paths": ["a.py"], "generated_initial_note": "a.py"},
                    {"annotation_id": "y", "public_issue": "p", "candidate_paths": ["b.py"], "generated_initial_note": "unsupported fact"},
                ],
            },
        )
        key_path = root / "key.json"
        write_sealed(
            key_path,
            {
                "schema_version": PACKET_KEY_SCHEMA,
                "model_key": "gemma-test",
                "regime_sha256": "a" * 64,
                "menu_construction_stratum": "stratum-test",
                "blinded_packet_artifact_sha256": packet["artifact_sha256"],
                "items": [
                    {
                        "annotation_id": "x",
                        "task_id": "task-x",
                        "repo": "org/a",
                        "actor_artifact_sha256": "1" * 64,
                        "note_scoreable_for_ces": True,
                        "note_token_count": 40,
                    },
                    {
                        "annotation_id": "y",
                        "task_id": "task-y",
                        "repo": "org/b",
                        "actor_artifact_sha256": "2" * 64,
                        "note_scoreable_for_ces": True,
                        "note_token_count": 50,
                    },
                ],
            },
        )

        def judgment(path: Path, judge: str, verdicts: tuple[str, str]) -> Path:
            write_sealed(
                path,
                {
                    "schema_version": JUDGMENT_SCHEMA,
                    "judge_id": judge,
                    "blinded_packet_artifact_sha256": packet["artifact_sha256"],
                    "blinded_to_task_outcomes": True,
                    "canonical_path_or_label_visible": False,
                    "evidence_outcomes_visible": False,
                    "items": [
                        {"annotation_id": "x", "verdict": verdicts[0], "reasoning": "r"},
                        {"annotation_id": "y", "verdict": verdicts[1], "reasoning": "r"},
                    ],
                },
            )
            return path

        return (
            packet_path,
            key_path,
            judgment(root / "judge-a.json", "a", ("faithful", "unfaithful")),
            judgment(root / "judge-b.json", "b", ("faithful", "unfaithful")),
        )

    def test_unanimous_blinded_judgments_compile_to_pipeline_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet, key, judge_a, judge_b = self._artifacts(root)
            result = compile_faithfulness_labels(
                packet_path=packet,
                key_path=key,
                judgment_paths=[judge_a, judge_b],
                output_path=root / "labels.json",
            )
            self.assertEqual(result["schema_version"], FAITHFUL_LABEL_SCHEMA)
            self.assertEqual([item["faithful"] for item in result["items"]], [True, False])
            self.assertTrue(all(item["adjudication_complete"] for item in result["items"]))
            self.assertEqual(result["independent_judge_count"], 2)
            self.assertEqual(result["pairwise_agreement"][0]["cohen_kappa"], 1.0)
            self.assertEqual(
                json.loads((root / "labels.json").read_text())["artifact_sha256"],
                result["artifact_sha256"],
            )

    def test_disagreement_cannot_silently_enter_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet, key, judge_a, _judge_b = self._artifacts(root)
            disagree = write_sealed(
                root / "disagree.json",
                {
                    "schema_version": JUDGMENT_SCHEMA,
                    "judge_id": "disagree",
                    "blinded_packet_artifact_sha256": json.loads(packet.read_text())["artifact_sha256"],
                    "blinded_to_task_outcomes": True,
                    "canonical_path_or_label_visible": False,
                    "evidence_outcomes_visible": False,
                    "items": [
                        {"annotation_id": "x", "verdict": "unfaithful", "reasoning": "r"},
                        {"annotation_id": "y", "verdict": "unfaithful", "reasoning": "r"},
                    ],
                },
            )
            with self.assertRaises(FaithfulnessProtocolError):
                compile_faithfulness_labels(
                    packet_path=packet,
                    key_path=key,
                    judgment_paths=[judge_a, root / "disagree.json"],
                    output_path=root / "labels.json",
                )

    def test_protected_path_failure_needs_no_rationale_judgment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet_path, key_path, _judge_a, _judge_b = self._artifacts(root)
            packet = json.loads(packet_path.read_text())
            path_oracle = write_sealed(
                root / "path-oracle.json",
                {
                    "schema_version": PATH_ORACLE_SCHEMA,
                    "model_key": "gemma-test",
                    "regime_sha256": "a" * 64,
                    "menu_construction_stratum": "stratum-test",
                    "blinded_packet_artifact_sha256": packet["artifact_sha256"],
                    "canonical_path_or_label_visible_to_rationale_judge": False,
                    "items": [
                        {
                            "annotation_id": "x",
                            "note_path_matches_canonical": False,
                            "failure_reason": "wrong path",
                        },
                        {
                            "annotation_id": "y",
                            "note_path_matches_canonical": True,
                            "failure_reason": None,
                        },
                    ],
                },
            )
            rationale = write_sealed(
                root / "rationale.json",
                {
                    "schema_version": JUDGMENT_SCHEMA,
                    "judge_id": "rationale",
                    "blinded_packet_artifact_sha256": packet["artifact_sha256"],
                    "blinded_to_task_outcomes": True,
                    "canonical_path_or_label_visible": False,
                    "evidence_outcomes_visible": False,
                    "items": [
                        {"annotation_id": "y", "verdict": "faithful", "reasoning": "supported"}
                    ],
                },
            )
            result = compile_faithfulness_labels(
                packet_path=packet_path,
                key_path=key_path,
                judgment_paths=[root / "rationale.json"],
                path_oracle_path=root / "path-oracle.json",
                output_path=root / "labels-with-path.json",
            )
            by_task = {item["task_id"]: item for item in result["items"]}
            self.assertFalse(by_task["task-x"]["faithful"])
            self.assertTrue(by_task["task-y"]["faithful"])
            self.assertTrue(result["protected_canonical_path_used_by_compiler"])


if __name__ == "__main__":
    unittest.main()
