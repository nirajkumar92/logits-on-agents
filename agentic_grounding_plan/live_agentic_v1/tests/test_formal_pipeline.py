from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
if str(HERE.parents[2]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[2]))

from agentic_grounding_plan.live_agentic_v1.branch_runner import exact_tree_snapshot
from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
    MENU_SCHEMA,
    PRIMARY_MENU_CONSTRUCTION,
    PRIMARY_PRIVATE_ELIGIBILITY_RULE,
    RANK_MATCHED_DISTRACTOR_POOL_SIZE,
    RANK_MATCHED_GOLD_RANK_CAP,
    RANK_MATCHED_MENU_CONSTRUCTION,
    RETRIEVER_VERSION,
)
from agentic_grounding_plan.live_agentic_v1.decision_menu_evaluation import (
    PRIVATE_LABEL_SCHEMA,
)
from agentic_grounding_plan.live_agentic_v1.episode_runner import (
    file_sha256,
    object_sha256,
    write_sealed,
)
from agentic_grounding_plan.live_agentic_v1.data.formal_builder import (
    CATALOG_SCHEMA,
    build_catalog,
    resolve_public_source,
)
from agentic_grounding_plan.live_agentic_v1.data import formal_builder as lcpl_formal_builder
from agentic_grounding_plan.live_agentic_v1.evaluation.formal import (
    evaluate_batch,
    evaluate_pair,
)
from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import (
    FormalPairRunner,
    FormalRunConfig,
    _compact_note,
    _note_messages,
    balanced_score,
    read_selected_file_evidence,
    semantic_mask_evidence,
    verify_catalog,
)
from agentic_grounding_plan.live_agentic_v1.fetch_v2_sources import source_tree_receipt


def make_repo(root: Path) -> None:
    files = {
        "alpha.py": "alpha unrelated\n",
        "beta.py": "beta unrelated\n",
        "gamma.py": "gamma unrelated\n",
        "gold.py": "class TargetSymbol:\n    pass\n",
        "epsilon.py": "epsilon unrelated\n",
    }
    for name, content in files.items():
        (root / name).write_text(content)


def menu_body(repo: Path) -> dict:
    return {
        "schema_version": MENU_SCHEMA,
        "artifact_type": "public_canonical_patch_file_localization_menu",
        "status": "frozen_before_model_runs",
        "task_id": "repo__one",
        "repo": "org/repo",
        "base_commit": "abc123",
        "public_problem_sha256": "public",
        "source_exact_sha256": exact_tree_snapshot(repo)["sha256"],
        "construction": PRIMARY_MENU_CONSTRUCTION,
        "endpoint": "canonical patch file localization proxy for next-action usefulness",
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": "production",
        "query_terms": ["targetsymbol"],
        "candidate_count": 5,
        "candidates": [
            {"label": "A", "path": "alpha.py"},
            {"label": "B", "path": "beta.py"},
            {"label": "C", "path": "gamma.py"},
            {"label": "D", "path": "gold.py"},
            {"label": "E", "path": "epsilon.py"},
        ],
        "construction_diagnostics_artifact_sha256": "a" * 64,
        "private_eligibility_rule": PRIMARY_PRIVATE_ELIGIBILITY_RULE,
        "candidate_replacement_after_private_check": False,
        "private_localization_material_present": False,
        "no_post_model_item_filtering": True,
    }


class FakeFormalTokenizer:
    eos_token_ids = {0}
    all_special_ids = [0]
    bos_token_id = None
    eos_token_id = 0
    pad_token_id = None
    unk_token_id = None

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]

    def decode(self, identifiers):
        return "".join(chr(int(identifier)) for identifier in identifiers)


class LabelPriorModel:
    """A is overwhelmingly preferred, but gold.py has weaker semantic evidence."""

    def __init__(self, *, truncate: bool = False) -> None:
        self.truncate = truncate
        self.config = SimpleNamespace(max_context_tokens=8192)
        self.tokenizer = FakeFormalTokenizer()

    def reset(self, **kwargs):
        return None

    def generate(self, messages, **kwargs):
        return {
            "raw_text": "gold.py contains TargetSymbol and likely requires modification.",
            "tokens": [
                {
                    "index": 1,
                    "token_id": 11,
                    "token_text": "gold.py",
                    "eos": False,
                    "full_vocab_entropy_nats": 1.2,
                    "full_vocab_varentropy_nats2": 0.4,
                    "full_vocab_renyi2_entropy_nats": 0.9,
                    "selected_token_logprob": -0.3,
                    "selected_token_nll": 0.3,
                    "top1_logprob": -0.2,
                    "top2_logprob": -1.0,
                    "top1_probability": 0.7,
                    "top2_probability": 0.2,
                    "top1_top2_probability_margin": 0.5,
                    "top1_top2_logit_margin": 0.8,
                    "selected_token_rank_pessimistic": 1,
                    "top5_probability_mass": 0.9,
                    "top20_probability_mass": 0.99,
                    "vocabulary_size": 100,
                    "normalized_probability_mass": 1.0,
                },
                {
                    "index": 2,
                    "token_id": 12,
                    "token_text": " likely",
                    "eos": False,
                    "full_vocab_entropy_nats": 1.7,
                    "full_vocab_varentropy_nats2": 0.6,
                    "full_vocab_renyi2_entropy_nats": 1.1,
                    "selected_token_logprob": -0.5,
                    "selected_token_nll": 0.5,
                    "top1_logprob": -0.3,
                    "top2_logprob": -1.2,
                    "top1_probability": 0.6,
                    "top2_probability": 0.2,
                    "top1_top2_probability_margin": 0.4,
                    "top1_top2_logit_margin": 0.9,
                    "selected_token_rank_pessimistic": 2,
                    "top5_probability_mass": 0.88,
                    "top20_probability_mass": 0.98,
                    "vocabulary_size": 100,
                    "normalized_probability_mass": 1.0,
                },
            ],
            "finish_reason": "length" if self.truncate else "stop",
            "model_id": "fake/model",
            "model_revision": "rev",
            "prompt_sha256": "note-prompt",
            "prompt_tokens": 20,
            "generation_tokens": 2,
            "generation_seed": kwargs.get("rng_seed"),
            "alignment_valid": True,
            "entropy_convention": "native",
            "effective_stop_token_ids": [1],
        }

    def score_completions(self, messages, completions):
        text = "\n".join(str(message.get("content", "")) for message in messages)
        mapping = dict(
            re.findall(
                r"^([A-E]): (?:inspect )?([^\n]+)$",
                text,
                flags=re.MULTILINE,
            )
        )
        logits = {
            label: (20.0 if label == "A" else 0.0)
            + (3.0 if mapping.get(label) == "gold.py" else 0.0)
            for label in completions
        }
        maximum = max(logits.values())
        denominator = sum(math.exp(value - maximum) for value in logits.values())
        probabilities = {
            label: math.exp(value - maximum) / denominator for label, value in logits.items()
        }
        return {
            "normalized_sequence_probabilities": probabilities,
            "normalized_sequence_logprobs": {
                label: math.log(probability) for label, probability in probabilities.items()
            },
            "details": {
                label: {
                    "token_count": 1,
                    "token_ids": [ord(label)],
                    "text": label,
                    "sequence_logprob": math.log(probabilities[label]),
                    "mean_token_logprob": math.log(probabilities[label]),
                    "tokenization": {"contextual_prompt_prefix_exact": True},
                }
                for label in completions
            },
            "prompt_messages": list(messages),
            "prompt_sha256": hashlib_sha(text),
        }

    def render_prompt_tokens(self, messages):
        rendered = "|".join(
            f"{message.get('role')}={message.get('content')}" for message in messages
        ) + "|assistant="
        token_ids = [ord(character) for character in rendered]
        return {
            "prompt_token_ids": token_ids,
            "prompt_token_count": len(token_ids),
            "prompt_sha256": object_sha256(token_ids),
            "rendered_messages": list(messages),
            "template_policy": {},
            "full_prompt_token_ids_persisted": False,
        }

    def score_fixed_prompt_completions(
        self,
        prompt_token_ids,
        *,
        validation_messages,
        completions,
        prompt_binding_receipt=None,
        forbidden_strings=None,
    ):
        if prompt_binding_receipt is not None and forbidden_strings is None:
            raise ValueError("fake bound scorer requires forbidden strings")
        validation_text = "\n".join(
            str(message.get("content", "")) for message in validation_messages
        )
        mapping = dict(
            re.findall(
                r"^([A-E]): (?:inspect )?([^\n]+)$",
                validation_text,
                flags=re.MULTILINE,
            )
        )
        fixed_text = self.tokenizer.decode(prompt_token_ids)
        semantic_signal = 3.0 if "class TargetSymbol" in fixed_text else 0.0
        logits = {
            label: (20.0 if label == "A" else 0.0)
            + (semantic_signal if mapping.get(label) == "gold.py" else 0.0)
            for label in completions
        }
        maximum = max(logits.values())
        denominator = sum(math.exp(value - maximum) for value in logits.values())
        probabilities = {
            label: math.exp(value - maximum) / denominator
            for label, value in logits.items()
        }
        score = {
            "normalized_sequence_probabilities": probabilities,
            "normalized_sequence_logprobs": {
                label: math.log(probability)
                for label, probability in probabilities.items()
            },
            "details": {
                label: {
                    "token_count": 1,
                    "token_ids": [ord(label)],
                    "text": label,
                    "sequence_logprob": math.log(probabilities[label]),
                    "mean_token_logprob": math.log(probabilities[label]),
                    "tokenization": {"contextual_prompt_prefix_exact": True},
                }
                for label in completions
            },
            "prompt_messages": list(validation_messages),
        }
        prompt_hash = object_sha256(list(prompt_token_ids))
        score.update(
            {
                "prompt_sha256": prompt_hash,
                "prompt_token_count": len(prompt_token_ids),
                "validation_prompt_sha256": object_sha256(
                    self.render_prompt_tokens(validation_messages)["prompt_token_ids"]
                ),
                "label_validation_receipt_sha256": hashlib_sha("labels"),
                "prompt_binding_receipt_sha256": (
                    None
                    if prompt_binding_receipt is None
                    else prompt_binding_receipt["receipt_sha256"]
                ),
                "fixed_prompt_token_ids_persisted": False,
            }
        )
        return score


class NoCallModel(LabelPriorModel):
    def reset(self, **kwargs):  # pragma: no cover - failure is the assertion.
        raise AssertionError("verified resume must not execute the model")


def hashlib_sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


class BalancedScoringTests(unittest.TestCase):
    def test_cyclic_log_pool_cancels_extreme_label_prior(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            make_repo(repo)
            menu = menu_body(repo)
            score = balanced_score(
                LabelPriorModel(), "TargetSymbol fails", menu, "gold.py is relevant."
            )
            self.assertEqual(score["raw_single_mapping_diagnostic"]["raw_score"]["choice"], "A")
            self.assertEqual(score["choice_path"], "gold.py")
            self.assertEqual(score["choice"], "D")
            self.assertAlmostEqual(sum(score["path_probabilities"].values()), 1.0)
            arithmetic = score["arithmetic_mean_path_probabilities_diagnostic"]
            self.assertLess(max(arithmetic.values()) - min(arithmetic.values()), 1e-6)
            self.assertGreater(score["path_probabilities"]["gold.py"], 0.8)
            self.assertGreater(score["top1_top2_path_probability_margin"], 0.6)
            self.assertEqual(
                score["pooling_rule"],
                "cyclic_mean_log_probability_then_path_softmax",
            )
            seen = [
                row["label_to_path"]["A"] for row in score["rotation_receipts"]
            ]
            self.assertEqual(set(seen), {row["path"] for row in menu["candidates"]})

    def test_note_context_is_label_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            make_repo(repo)
            content = _note_messages("TargetSymbol fails", menu_body(repo))[1]["content"]
            self.assertNotRegex(content, r"(?m)^[A-E]:")
            self.assertIn("gold.py", content)

    def test_ces_scoreability_uses_native_validity_not_style(self):
        generation = LabelPriorModel().generate([], rng_seed=17)
        generation["raw_text"] = "gold.py likely needs the fix\nwithout ideal one-line style"
        compact = _compact_note(
            generation,
            max_tokens=128,
            candidate_paths=["gold.py", "alpha.py"],
        )
        self.assertTrue(compact["scoreable_for_ces"])
        self.assertTrue(compact["expanded_logit_metrics_complete"])
        self.assertEqual(
            compact["token_trace_schema_version"],
            "lcpl-compact-native-logit-trace-v3-registry",
        )
        self.assertFalse(
            compact["style_diagnostic"]["one_sentence_at_most_35_words"]
        )

        missing_optional = LabelPriorModel().generate([], rng_seed=17)
        missing_optional["tokens"][0].pop("full_vocab_varentropy_nats2")
        feature_specific = _compact_note(
            missing_optional,
            max_tokens=128,
            candidate_paths=["gold.py", "alpha.py"],
        )
        self.assertTrue(feature_specific["scoreable_for_ces"])
        self.assertFalse(feature_specific["expanded_logit_metrics_complete"])

        generation["alignment_valid"] = False
        invalid = _compact_note(
            generation,
            max_tokens=128,
            candidate_paths=["gold.py", "alpha.py"],
        )
        self.assertFalse(invalid["scoreable_for_ces"])
        self.assertIn("native_token_alignment_invalid", invalid["unscoreable_reasons"])

        generation["alignment_valid"] = True
        generation["tokens"][0]["full_vocab_entropy_nats"] = float("nan")
        nonfinite = _compact_note(
            generation,
            max_tokens=128,
            candidate_paths=["gold.py", "alpha.py"],
        )
        self.assertFalse(nonfinite["scoreable_for_ces"])
        self.assertIsNone(nonfinite["token_trace"][0]["full_vocab_entropy_nats"])
        json.dumps(nonfinite, allow_nan=False)

        generation = LabelPriorModel().generate([], rng_seed=17)
        generation["raw_text"] = None
        generation["tokens"][0]["token_id"] = "not-an-integer"
        invalid_id = _compact_note(
            generation,
            max_tokens=128,
            candidate_paths=["gold.py", "alpha.py"],
        )
        self.assertFalse(invalid_id["scoreable_for_ces"])
        self.assertIn("empty_note_text", invalid_id["unscoreable_reasons"])
        self.assertTrue(
            any("token_id_missing_or_invalid" in reason for reason in invalid_id["unscoreable_reasons"])
        )

        generation = LabelPriorModel().generate([], rng_seed=17)
        generation["raw_text"] = "Option D points to gold.py because the issue names TargetSymbol."
        label_note = _compact_note(
            generation,
            max_tokens=128,
            candidate_paths=["gold.py", "alpha.py"],
        )
        self.assertTrue(label_note["scoreable_for_ces"])
        self.assertFalse(label_note["label_free_path_diagnostic"]["valid"])
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            make_repo(repo)
            decision = balanced_score(
                LabelPriorModel(),
                "TargetSymbol fails",
                menu_body(repo),
                label_note["raw_text"],
            )
        self.assertTrue(decision["valid_primary_use"])


class ReadOnlyAndPairTests(unittest.TestCase):
    def _catalog(
        self,
        root: Path,
        repo: Path,
        *,
        stratum: str = PRIMARY_MENU_CONSTRUCTION,
    ) -> tuple[dict, Path, Path]:
        menus = root / "menus"
        raw_menu = menu_body(repo)
        if stratum == RANK_MATCHED_MENU_CONSTRUCTION:
            raw_menu.pop("private_eligibility_rule")
            raw_menu.update(
                {
                    "artifact_type": (
                        "public_rank_matched_canonical_patch_file_localization_menu"
                    ),
                    "construction": RANK_MATCHED_MENU_CONSTRUCTION,
                    "construction_conditioning": (
                        "explicitly_gold_conditioned_rank_matched"
                    ),
                    "rank_matched_design": {
                        "gold_rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
                        "exact_match_fields": [
                            "path_role", "suffix", "depth_bucket"
                        ],
                        "distractor_pool_size": RANK_MATCHED_DISTRACTOR_POOL_SIZE,
                        "selected_distractor_count": 4,
                        "distractor_salt_commitment_sha256": "b" * 64,
                        "label_salt_commitment_sha256": "c" * 64,
                    },
                }
            )
        selector = (
            "primary_top5"
            if stratum == PRIMARY_MENU_CONSTRUCTION
            else "rank_matched"
        )
        menu = write_sealed(menus / "repo__one.json", raw_menu)
        item = {
            "task_id": "repo__one",
            "split": "fit",
            "repo": "org/repo",
            "version": "1.0",
            "base_commit": "abc123",
            "problem_statement": "TargetSymbol fails and needs a canonical fix.",
            "public_problem_sha256": "public",
            "source_path": str(repo),
            "source_exact_sha256": menu["source_exact_sha256"],
            "source_receipt": {
                "origin": "unified_pristine_fit_dev_source_catalog",
                "owner_read_only": True,
                "source_path": str(repo),
                "source_tree_sha256": source_tree_receipt(repo)[
                    "source_tree_sha256"
                ],
            },
            "public_menu_path": str((menus / "repo__one.json").resolve()),
            "public_menu_file_sha256": file_sha256(menus / "repo__one.json"),
            "public_menu_artifact_sha256": menu["artifact_sha256"],
            "menu_construction_stratum": stratum,
            "private_label_built": True,
            "private_label_path_disclosed_to_actor": False,
        }
        catalog = write_sealed(
            root / "catalog.json",
            {
                "schema_version": CATALOG_SCHEMA,
                "artifact_type": "actor_safe_fit_dev_lcpl_catalog",
                "status": "frozen_before_model_runs",
                "menu_construction_stratum": stratum,
                "construction_selector": selector,
                "strata_combined": False,
                "authorized_splits": ["fit"],
                "required_public_menu_schema": MENU_SCHEMA,
                "test_or_reserve_rows_included": False,
                "items": [item],
                "private_patch_or_label_present": False,
                "no_post_model_item_filtering": True,
            },
        )
        self.assertNotEqual(
            item["source_receipt"]["source_tree_sha256"],
            item["source_exact_sha256"],
            "regression fixture must exercise both independent digest definitions",
        )
        private_body = {
                "schema_version": PRIVATE_LABEL_SCHEMA,
                "artifact_type": "private_canonical_patch_file_localization",
                "task_id": "repo__one",
                "repo": "org/repo",
                "base_commit": "abc123",
                "canonical_gold_path": "gold.py",
                "canonical_gold_label": "D",
                "all_gold_modified_paths": ["gold.py"],
                "status": "frozen_before_model_runs",
                "coverage_gate_passed": True,
                "public_top5_frozen_before_private_patch_read": True,
                "candidate_replacement_after_gold_check": False,
                "public_diagnostics_artifact_sha256": "a" * 64,
                "public_diagnostics_path_disclosed_to_actor": False,
                "other_gold_paths_excluded_from_distractors": True,
                "no_post_model_item_filtering": True,
                "public_menu_artifact_sha256": menu["artifact_sha256"],
        }
        if stratum == RANK_MATCHED_MENU_CONSTRUCTION:
            private_body.pop("public_top5_frozen_before_private_patch_read")
            private_body.update(
                {
                    "artifact_type": (
                        "private_rank_matched_canonical_patch_file_localization"
                    ),
                    "construction": RANK_MATCHED_MENU_CONSTRUCTION,
                    "salts_disclosed_to_actor": False,
                    "gold_public_retrieval_rank": 1,
                    "rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
                    "exact_match_signature": {
                        "path_role": "production",
                        "suffix": ".py",
                        "depth_bucket": "0-1",
                    },
                    "non_gold_exact_stratum_count": 12,
                    "distractor_pool_path_hashes": [
                        f"{index:064x}"
                        for index in range(RANK_MATCHED_DISTRACTOR_POOL_SIZE)
                    ],
                }
            )
        private = write_sealed(
            root / "private" / "repo__one" / "private_localization.json",
            private_body,
        )
        return catalog, root / "catalog.json", root / "private" / "repo__one" / "private_localization.json"

    def test_fixed_reader_does_not_copy_or_mutate_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary) / "repo"
            repo.mkdir()
            make_repo(repo)
            before = exact_tree_snapshot(repo)
            evidence = read_selected_file_evidence(
                repo, "gold.py", ["targetsymbol"], max_chars=1000
            )
            self.assertIn("TargetSymbol", evidence["output"])
            self.assertEqual(before, exact_tree_snapshot(repo))

            masked = semantic_mask_evidence(evidence)
            self.assertEqual(len(masked["output"]), len(evidence["output"]))
            for original, replacement in zip(evidence["output"], masked["output"]):
                expected = (
                    "x"
                    if original.isascii() and (original.isalnum() or original == "_")
                    else original
                )
                self.assertEqual(replacement, expected)
            self.assertTrue(masked["character_count_preserved"])
            self.assertEqual(before, exact_tree_snapshot(repo))

    def test_pair_runner_is_clone_free_and_private_evaluation_is_post_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            catalog, catalog_path, private_path = self._catalog(root, repo)
            opened = verify_catalog(catalog_path)
            runner = FormalPairRunner(
                model=LabelPriorModel(),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                catalog=opened,
                output_root=root / "runs",
            )
            result = runner.run_item(opened["items"][0], FormalRunConfig())
            self.assertFalse(result["workspace_clone_created"])
            self.assertTrue(result["paired_contract"]["byte_identical_initial_prefix"])
            self.assertEqual(
                result["placebo_note"]["generation_provenance"]["generation_seed"],
                result["evidence_note"]["generation_provenance"]["generation_seed"],
            )
            masked = result["diagnostic_character_masked_evidence"]
            self.assertEqual(
                masked["raw_character_count"], masked["masked_character_count"]
            )
            self.assertEqual(
                result["paired_contract"][
                    "diagnostic_character_mask_note_prompt_compute"
                ][
                    "masked_to_raw_prompt_token_ratio"
                ],
                1.0,
            )
            self.assertIn(
                "1-for-1 neutral replacement",
                result["paired_contract"]["primary_contrast"],
            )
            self.assertTrue(
                result["paired_contract"][
                    "all_primary_prompt_token_counts_exactly_matched"
                ]
            )
            self.assertFalse(
                result["paired_contract"]["primary_branch_note_generation_used"]
            )
            self.assertEqual(len(result["primary_token_matched_receipts"]), 5)
            self.assertEqual(result["evidence_decision"]["choice_path"], "gold.py")
            self.assertEqual(result["placebo_decision"]["choice_path"], "alpha.py")
            self.assertIn("direct fixed-prompt", result["evidence_decision"]["metric_scope"])
            self.assertTrue(
                all(
                    row["real_prompt_token_count"]
                    == row["masked_prompt_token_count"]
                    for row in result["primary_token_matched_receipts"]
                )
            )
            self.assertEqual(list((root / "runs").rglob("workspace")), [])
            actor_path = next((root / "runs").rglob("actor_pair.json"))
            resumed = FormalPairRunner(
                model=NoCallModel(),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                catalog=opened,
                output_root=root / "runs",
            ).run_item(opened["items"][0], FormalRunConfig(), resume=True)
            self.assertEqual(resumed["artifact_sha256"], result["artifact_sha256"])
            evaluation = evaluate_pair(
                actor_pair_path=actor_path,
                private_label_path=private_path,
                output_path=root / "evaluation.json",
            )
            self.assertIn("evidence_increment_over_placebo", evaluation)
            self.assertEqual(evaluation["evidence_increment_over_placebo"], 1)
            self.assertIn("evidence_gold_mass_increment_over_placebo", evaluation)
            self.assertNotIn("canonical_gold_path", json.dumps(evaluation))

            batch_root = root / "batch_evaluations"
            summary = evaluate_batch(
                actor_root=root / "runs",
                private_root=private_path.parent.parent,
                output_root=batch_root,
            )
            self.assertEqual(summary["created_count"], 1)
            self.assertEqual(summary["pair_count"], 1)
            resumed_summary = evaluate_batch(
                actor_root=root / "runs",
                private_root=private_path.parent.parent,
                output_root=batch_root,
                resume=True,
            )
            self.assertEqual(resumed_summary["resumed_count"], 1)
            self.assertNotIn("canonical_gold_path", json.dumps(resumed_summary))

            (actor_path.parent / "partial.tmp").write_text("unexpected")
            with self.assertRaises(RuntimeError):
                FormalPairRunner(
                    model=NoCallModel(),
                    model_key="fake",
                    model_entry={"repository": "fake/model", "revision": "rev"},
                    catalog=opened,
                    output_root=root / "runs",
                ).run_item(opened["items"][0], FormalRunConfig(), resume=True)

    def test_truncated_note_is_retained_but_unscoreable_for_ces(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            catalog, _, _ = self._catalog(root, repo)
            runner = FormalPairRunner(
                model=LabelPriorModel(truncate=True),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                catalog=catalog,
                output_root=root / "runs",
            )
            result = runner.run_item(catalog["items"][0], FormalRunConfig())
            self.assertFalse(result["initial_note"]["scoreable_for_ces"])
            self.assertEqual(
                result["initial_note"]["unscoreable_reason"],
                "generation_truncated_at_note_limit",
            )

    def test_rank_matched_stratum_has_separate_identity_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            catalog, catalog_path, private_path = self._catalog(
                root, repo, stratum=RANK_MATCHED_MENU_CONSTRUCTION
            )
            opened = verify_catalog(catalog_path)
            result = FormalPairRunner(
                model=LabelPriorModel(),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                catalog=opened,
                output_root=root / "runs",
            ).run_item(opened["items"][0], FormalRunConfig())
            self.assertEqual(
                result["menu_construction_stratum"],
                RANK_MATCHED_MENU_CONSTRUCTION,
            )
            self.assertEqual(result["construction_selector"], "rank_matched")
            self.assertFalse(result["strata_combined"])
            actor_path = next((root / "runs" / "rank_matched").rglob("actor_pair.json"))
            evaluation = evaluate_pair(
                actor_pair_path=actor_path,
                private_label_path=private_path,
                output_path=root / "rank_evaluation.json",
            )
            self.assertEqual(
                evaluation["menu_construction_stratum"],
                RANK_MATCHED_MENU_CONSTRUCTION,
            )
            self.assertFalse(evaluation["strata_combined"])


class CatalogBoundaryTests(unittest.TestCase):
    def test_source_resolver_rejects_test_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            source.mkdir()
            with self.assertRaises(PermissionError):
                resolve_public_source(
                    {
                        "partition": "test",
                        "task_id": "forbidden",
                        "source_available": True,
                        "source_path": str(source),
                    },
                    v2_manifest={"artifact_sha256": "x"},
                    clean_catalog={"artifact_sha256": "clean"},
                    clean_sources_by_id={},
                )

    def test_catalog_builder_freezes_public_menu_and_separates_private_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            make_repo(source)
            for index in range(13):
                (source / f"distractor_{index:02d}.py").write_text(
                    f"unrelated_value_{index} = {index}\n"
                )
            problem = "TargetSymbol fails and needs a canonical fix."
            task_id = "repo__one"
            metadata_path = root / "metadata.json"
            metadata_path.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": task_id,
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "problem_statement": problem,
                            "patch": "diff --git a/gold.py b/gold.py\n+++ b/gold.py\n",
                        }
                    ]
                )
            )
            v2_path = root / "v2.json"
            v1_path = root / "v1.json"
            v2_path.write_text("{}")
            v1_path.write_text("{}")
            clean_catalog_path = root / "clean_catalog.json"
            clean_catalog_path.write_text("{}")
            entry = {
                "task_id": task_id,
                "partition": "fit",
                "repo": "org/repo",
                "version": "1.0",
                "base_commit": "abc123",
                "public_problem_sha256": hashlib_sha(problem),
                "public_row_sha256": "row-hash",
                "allocation_generation": "v2_fresh_reserve_reallocation",
                "source_available": True,
                "source_path": str(source),
            }
            v2 = {
                "artifact_sha256": "v2-artifact",
                "partitions": {
                    "fit": [entry],
                    "dev": [],
                    "test_id_locked": [],
                    "test_ood_locked": [],
                    "test_reserves_locked_v2": [],
                },
            }
            v1 = {"artifact_sha256": "v1-artifact"}
            clean_entry = {
                "task_id": task_id,
                "split": "fit",
                "repo": "org/repo",
                "version": "1.0",
                "base_commit": "abc123",
                "allocation_generation": "v2_fresh_reserve_reallocation",
                "source_path": str(source),
                "source_tree_sha256": exact_tree_snapshot(source)["sha256"],
                "archive_sha256": "archive",
                "original_receipt_file_sha256": "receipt",
                "owner_read_only": True,
            }
            clean_catalog = {
                "artifact_sha256": "clean-artifact",
                "provenance": {"v2_manifest_artifact_sha256": "v2-artifact"},
                "items": [clean_entry],
            }
            public_menu_root = root / "public_menus"
            private_root = root / "private"
            catalog_path = root / "catalog.json"
            with mock.patch.object(
                lcpl_formal_builder,
                "_load_manifests",
                return_value=(v2, v1),
            ), mock.patch.object(
                lcpl_formal_builder,
                "validate_clean_source_catalog",
                return_value=clean_catalog,
            ), mock.patch.object(
                lcpl_formal_builder,
                "catalog_index",
                return_value={task_id: clean_entry},
            ):
                catalog, private_summary = build_catalog(
                    v2_path=v2_path,
                    v1_path=v1_path,
                    metadata_path=metadata_path,
                    clean_source_catalog_path=clean_catalog_path,
                    public_menu_root=public_menu_root,
                    private_root=private_root,
                    catalog_path=catalog_path,
                    splits=("fit",),
                    construction="primary_top5",
                )
                rank_public_root = root / "rank_public_menus"
                rank_private_root = root / "rank_private"
                rank_catalog_path = root / "rank_catalog.json"
                rank_catalog, rank_private_summary = build_catalog(
                    v2_path=v2_path,
                    v1_path=v1_path,
                    metadata_path=metadata_path,
                    clean_source_catalog_path=clean_catalog_path,
                    public_menu_root=rank_public_root,
                    private_root=rank_private_root,
                    catalog_path=rank_catalog_path,
                    splits=("fit",),
                    construction="rank_matched",
                )
            self.assertEqual(catalog["available_item_count"], 1)
            self.assertEqual(
                catalog["menu_construction_stratum"], PRIMARY_MENU_CONSTRUCTION
            )
            self.assertFalse(catalog["strata_combined"])
            menu = json.loads((public_menu_root / f"{task_id}.json").read_text())
            self.assertEqual(len(menu["candidates"]), 5)
            self.assertNotIn("canonical_gold_path", menu)
            private_label = json.loads(
                (private_root / task_id / "private_localization.json").read_text()
            )
            self.assertEqual(private_label["canonical_gold_path"], "gold.py")
            self.assertEqual(catalog["items"][0]["source_path"], str(source.resolve()))
            self.assertFalse(catalog["private_patch_or_label_present"])
            self.assertNotIn("private_label_artifact_sha256", json.dumps(catalog))
            self.assertEqual(
                private_summary["public_catalog_artifact_sha256"],
                catalog["artifact_sha256"],
            )
            self.assertEqual(rank_catalog["available_item_count"], 1)
            self.assertEqual(
                rank_catalog["menu_construction_stratum"],
                RANK_MATCHED_MENU_CONSTRUCTION,
            )
            self.assertEqual(rank_catalog["construction_selector"], "rank_matched")
            self.assertFalse(rank_catalog["strata_combined"])
            rank_menu = json.loads(
                (rank_public_root / f"{task_id}.json").read_text()
            )
            self.assertEqual(
                rank_menu["construction"], RANK_MATCHED_MENU_CONSTRUCTION
            )
            self.assertNotIn("private_eligibility_rule", rank_menu)
            self.assertEqual(
                rank_private_summary["public_catalog_artifact_sha256"],
                rank_catalog["artifact_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
