from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE.parents[2]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[2]))

from agentic_grounding_plan.live_agentic_v1.branch_runner import exact_tree_snapshot
from agentic_grounding_plan.live_agentic_v1.decision_menu_evaluation import (
    MenuCoverageUnavailable,
    build_private_item,
    build_private_label,
    build_private_rank_matched_item,
    evaluate_actor_result,
)
from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
    DecisionMenuConfig,
    DecisionMenuRunner,
    MENU_SCHEMA,
    PRIMARY_MENU_CONSTRUCTION,
    RANK_MATCHED_MENU_CONSTRUCTION,
    RETRIEVER_VERSION,
    _note_prompt,
    _reconsideration_note_messages,
    evidence_window,
    extract_query_terms,
    generate_decision_note,
    load_public_menu,
    path_role,
    rank_candidate_files,
    retrieval_decision,
    score_balanced_menu,
    score_menu,
)
from agentic_grounding_plan.live_agentic_v1.episode_runner import (
    QualifiedSmokeTask,
    write_sealed,
)
from agentic_grounding_plan.live_agentic_v1.mlx_adapter import (
    ActionLabelTokenizationError,
)


class FakeMenuModel:
    def __init__(self, *, invalid_tokenization: bool = False) -> None:
        self.invalid_tokenization = invalid_tokenization
        self.config = SimpleNamespace(max_context_tokens=8192)
        self.calls = 0

    def reset(self, **kwargs):
        self.calls = 0

    def generate(self, messages, **kwargs):
        return {
            "raw_text": "The candidate paths suggest a likely implementation file.",
            "finish_reason": "stop",
            "alignment_valid": True,
            "tokens": [
                {
                    "token_id": 11,
                    "eos": False,
                    "full_vocab_entropy_nats": 1.2,
                    "selected_token_nll": 0.3,
                },
                {
                    "token_id": 12,
                    "eos": False,
                    "full_vocab_entropy_nats": 1.8,
                    "selected_token_nll": 0.5,
                },
            ],
            "prompt_messages": list(messages),
        }

    def score_completions(self, messages, completions):
        self.calls += 1
        evidence = any(
            "<repository_evidence>" in str(message.get("content", ""))
            and "NO_NEW_REPOSITORY_EVIDENCE" not in str(message.get("content", ""))
            for message in messages
        )
        target_path = "beta.py" if evidence else "alpha.py"
        prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
        match = re.search(
            rf"(?m)^([A-E]): inspect {re.escape(target_path)}$", prompt_text
        )
        target_label = match.group(1) if match else "A"
        probabilities = {label: 0.075 for label in completions}
        probabilities[target_label] = 0.70
        details = {
            label: {
                "token_count": 2 if self.invalid_tokenization and label == "E" else 1,
                "token_ids": [ord(label)],
                "text": label,
                "sequence_logprob": math.log(probabilities[label]),
                "mean_token_logprob": math.log(probabilities[label]),
                "tokenization": {"contextual_prompt_prefix_exact": True},
            }
            for label in completions
        }
        return {
            "normalized_sequence_probabilities": probabilities,
            "normalized_sequence_logprobs": {
                label: math.log(probability)
                for label, probability in probabilities.items()
            },
            "details": details,
            "prompt_messages": list(messages),
            "prompt_sha256": f"prompt-{self.calls}",
        }


class FakeReadOnlyEnvironment:
    def __init__(self, workspace, **kwargs):
        self.workspace = Path(workspace)

    def capture_snapshot(self):
        return exact_tree_snapshot(self.workspace)

    def execute(self, action):
        return {
            "command": action["command"],
            "output": "class CorrectLocation:\n    pass\n",
            "returncode": 0,
            "output_truncated": False,
        }


class StaticNoteModel:
    def __init__(self, generation):
        self.generation = generation

    def generate(self, messages, **kwargs):
        return {**self.generation, "prompt_messages": list(messages)}


class FixedLabelBiasModel(FakeMenuModel):
    def score_completions(self, messages, completions):
        result = super().score_completions([{"role": "user", "content": "choose"}], completions)
        return result


class AdditiveLabelAndPathBiasModel(FakeMenuModel):
    """Synthetic scorer with a dominant A prior and weaker b.py evidence."""

    def score_completions(self, messages, completions):
        self.calls += 1
        prompt_text = "\n".join(
            str(message.get("content", "")) for message in messages
        )
        mapping = dict(
            re.findall(r"(?m)^([A-E]): inspect ([^\n]+)$", prompt_text)
        )
        logits = {
            label: (9.0 if label == "A" else 0.0)
            + (1.5 if mapping.get(label) == "b.py" else 0.0)
            for label in completions
        }
        maximum = max(logits.values())
        denominator = math.fsum(math.exp(value - maximum) for value in logits.values())
        probabilities = {
            label: math.exp(value - maximum) / denominator
            for label, value in logits.items()
        }
        return {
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
            "prompt_messages": list(messages),
            "prompt_sha256": f"additive-prompt-{self.calls}",
        }


def make_repo(root: Path) -> None:
    files = {
        "alpha.py": "def unrelated():\n    return 1\n",
        "beta.py": "class CorrectLocation:\n    filtered_relation = True\n",
        "gamma.py": "def select_related():\n    return None\n",
        "delta.py": "pool_style = object()\n",
        "epsilon.py": "tournament = object()\n",
        "zeta.py": "misc = 1\n",
    }
    for name, text in files.items():
        (root / name).write_text(text)


class RetrievalTests(unittest.TestCase):
    def test_frozen_path_role_regex(self):
        for path in (
            "tests/unit/parser.py",
            "src/testing/helpers.py",
            "pkg/test_parser.py",
            "pkg/parser_test.py",
            "pkg/parser_tests.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(path_role(path), "test")
        for path in (
            "src/parser.py",
            "contest/runner.py",
            "pkg/testament.py",
            "pkg/latest.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(path_role(path), "production")

    def test_terms_and_ranked_menu_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            make_repo(repo)
            issue = "FilteredRelation select_related PoolStyle tournament_pool fails"
            first = rank_candidate_files(repo, issue, task_id="repo__one")
            second = rank_candidate_files(repo, issue, task_id="repo__one")
            self.assertEqual(first, second)
            self.assertEqual([row["label"] for row in first["candidates"]], list("ABCDE"))
            self.assertFalse(first["private_localization_material_present"])
            self.assertIn("filteredrelation", extract_query_terms(issue))

    def test_evidence_window_is_bounded_and_safe(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            make_repo(repo)
            window = evidence_window(repo, "beta.py", ["filtered_relation"])
            self.assertEqual(window["path"], "beta.py")
            self.assertIn("sed -n", window["command"])
            with self.assertRaises(ValueError):
                evidence_window(repo, "../secret.py", ["secret"])


class NativeDecisionTests(unittest.TestCase):
    @staticmethod
    def _note_generation(
        text="First sentence. Second sentence.",
        *,
        finish_reason="stop",
        alignment_valid=True,
        entropy=1.2,
    ):
        tokens = [] if not text else [
            {
                "token_id": 11,
                "eos": False,
                "full_vocab_entropy_nats": entropy,
                "selected_token_nll": 0.3,
            }
        ]
        return {
            "raw_text": text,
            "finish_reason": finish_reason,
            "alignment_valid": alignment_valid,
            "tokens": tokens,
        }

    def _generate_note(self, generation):
        return generate_decision_note(
            StaticNoteModel(generation),
            [{"role": "user", "content": "Choose a file."}],
            seed=17,
            max_tokens=128,
            namespace="decision_note",
        )

    def test_complete_multisentence_note_is_ces_scoreable_but_style_invalid(self):
        note = self._generate_note(self._note_generation())
        features = note["features"]
        self.assertFalse(features["one_sentence_protocol_valid"])
        self.assertTrue(features["style_protocol_diagnostic_only"])
        self.assertTrue(features["scoreable_for_ces_reference"])
        self.assertEqual(features["scoreability_failures"], [])

    def test_invalid_native_note_traces_are_unscoreable_not_silently_dropped(self):
        cases = {
            "length": self._note_generation(finish_reason="length"),
            "empty": self._note_generation(text=""),
            "unaligned": self._note_generation(alignment_valid=False),
            "nonfinite": self._note_generation(entropy=float("nan")),
        }
        for name, generation in cases.items():
            with self.subTest(name=name):
                features = self._generate_note(generation)["features"]
                self.assertFalse(features["scoreable_for_ces_reference"])
                self.assertTrue(features["scoreability_failures"])
        nonfinite = self._generate_note(cases["nonfinite"])["features"]
        self.assertIsNone(nonfinite["entropy_trace"][0])
        self.assertIn(
            "token_0_full_vocab_entropy_nats_nonfinite",
            nonfinite["native_trace_validation_errors"],
        )

    def test_note_prompts_never_expose_letter_mapping(self):
        menu = {
            "candidates": [
                {"label": label, "path": f"{label.lower()}.py"}
                for label in "ABCDE"
            ]
        }
        initial = _note_prompt("A parser problem", menu)
        reconsider = _reconsideration_note_messages(
            "A parser problem",
            menu,
            initial_path="a.py",
            candidate_path="a.py",
            evidence_output="def parse(): pass",
            evidence_was_retrieved=True,
        )
        for messages in (initial, reconsider):
            rendered = "\n".join(message["content"] for message in messages)
            self.assertIn("- a.py", rendered)
            self.assertNotRegex(rendered, r"(?m)^[A-E]: inspect ")

    def test_exact_label_distribution_and_metrics(self):
        score = score_menu(FakeMenuModel(), [{"role": "user", "content": "choose"}])
        self.assertEqual(score["choice"], "A")
        self.assertAlmostEqual(sum(score["candidate_probabilities"].values()), 1.0)
        self.assertGreater(score["candidate_entropy_normalized"], 0.0)
        self.assertTrue(score["valid_primary_use"])

    def test_multitoken_label_is_unavailable_not_approximated(self):
        with self.assertRaises(ActionLabelTokenizationError):
            score_menu(
                FakeMenuModel(invalid_tokenization=True),
                [{"role": "user", "content": "choose"}],
            )

    def test_cyclic_mapping_cancels_fixed_label_prior(self):
        menu = {
            "candidates": [
                {"label": label, "path": f"{label.lower()}.py"}
                for label in "ABCDE"
            ]
        }
        balanced = score_balanced_menu(
            FixedLabelBiasModel(),
            problem_statement="A parser problem",
            menu=menu,
            decision_note=None,
        )
        for probability in balanced["candidate_probabilities"].values():
            self.assertAlmostEqual(probability, 0.2)
        self.assertAlmostEqual(balanced["candidate_entropy_normalized"], 1.0)

    def test_log_pool_cancels_label_prior_without_erasing_path_signal(self):
        menu = {
            "candidates": [
                {"label": label, "path": f"{label.lower()}.py"}
                for label in "ABCDE"
            ]
        }
        balanced = score_balanced_menu(
            AdditiveLabelAndPathBiasModel(),
            problem_statement="A parser problem",
            menu=menu,
            decision_note=None,
        )
        arithmetic = balanced["arithmetic_mean_path_probabilities_diagnostic"]
        self.assertLess(max(arithmetic.values()) - min(arithmetic.values()), 0.001)
        self.assertEqual(
            balanced["raw_single_map_diagnostic"]["raw_label_choice"], "A"
        )
        self.assertEqual(balanced["choice_path"], "b.py")
        self.assertEqual(balanced["choice"], "B")
        self.assertGreater(balanced["path_probabilities"]["b.py"], 0.5)

    def test_trigger_is_strict_and_random_is_stable(self):
        score = {"candidate_entropy_normalized": 0.5}
        strict = retrieval_decision(
            DecisionMenuConfig(arm="P_TRIGGER", trigger_threshold=0.5),
            task_id="task",
            model_key="model",
            initial_score=score,
        )
        self.assertFalse(strict["retrieve"])
        config = DecisionMenuConfig(arm="P_RANDOM", random_probability=0.5)
        one = retrieval_decision(
            config, task_id="task", model_key="model", initial_score=score
        )
        two = retrieval_decision(
            config, task_id="task", model_key="model", initial_score=score
        )
        self.assertEqual(one, two)


class RunnerAndPrivateBoundaryTests(unittest.TestCase):
    def _task(self, repo: Path) -> QualifiedSmokeTask:
        actor = {
            "task_id": "repo__one",
            "repo": "org/repo",
            "base_commit": "abc123",
            "problem_statement": (
                "FilteredRelation select_related PoolStyle tournament_pool fails"
            ),
            "workspace_source": str(repo),
            "python_executable": sys.executable,
        }
        return QualifiedSmokeTask(
            actor=actor,
            registry={"public_problem_sha256": "unused", "selection_hash": "unused"},
            actor_row_sha256="actor-row",
        )

    def _public_menu(self, root: Path, repo: Path) -> Path:
        menu_root = root / "menus"
        body = {
            "schema_version": MENU_SCHEMA,
            "artifact_type": "public_canonical_patch_file_localization_menu",
            "status": "frozen_before_model_runs",
            "task_id": "repo__one",
            "repo": "org/repo",
            "base_commit": "abc123",
            "public_problem_sha256": "test",
            "source_exact_sha256": exact_tree_snapshot(repo)["sha256"],
            "construction": PRIMARY_MENU_CONSTRUCTION,
            "endpoint": "canonical patch file localization proxy for next-action usefulness",
            "retriever_version": RETRIEVER_VERSION,
            "candidate_role_filter": "production",
            "query_terms": ["filteredrelation", "select_related"],
            "candidate_count": 5,
            "candidates": [
                {"label": "A", "path": "alpha.py"},
                {"label": "B", "path": "beta.py"},
                {"label": "C", "path": "gamma.py"},
                {"label": "D", "path": "delta.py"},
                {"label": "E", "path": "epsilon.py"},
            ],
            "construction_diagnostics_artifact_sha256": "0" * 64,
            "private_eligibility_rule": (
                "exactly one patch-modified source path must already occur in the "
                "frozen public-only top-five"
            ),
            "candidate_replacement_after_private_check": False,
            "private_localization_material_present": False,
            "no_post_model_item_filtering": True,
        }
        write_sealed(menu_root / "repo__one.json", body)
        return menu_root

    def test_actor_runner_retrieves_live_evidence_but_has_no_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            runner = DecisionMenuRunner(
                model=FakeMenuModel(),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                output_root=root / "runs",
                public_menu_root=self._public_menu(root, repo),
            )
            result = runner.run(
                self._task(repo), DecisionMenuConfig(arm="P_ALWAYS")
            )
            self.assertEqual(result["initial_decision"]["choice"], "A")
            self.assertEqual(result["final_decision"]["choice"], "B")
            self.assertTrue(result["evidence"]["workspace_unchanged"])
            serialized = json.dumps(result)
            self.assertNotIn("gold_modified", serialized)
            self.assertFalse(result["protected_evaluation"]["invoked"])

    def test_public_loader_fails_closed_on_frozen_construction_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            menu_path = self._public_menu(root, repo) / "repo__one.json"
            original = json.loads(menu_path.read_text())
            original.pop("artifact_sha256")
            mutations = {
                "retriever_version": {"retriever_version": "unreviewed-retriever"},
                "private_eligibility_rule": {
                    "private_eligibility_rule": "inject a gold path if needed"
                },
                "candidate_replacement_after_private_check": {
                    "candidate_replacement_after_private_check": True
                },
                "no_post_model_item_filtering": {
                    "no_post_model_item_filtering": False
                },
            }
            for name, mutation in mutations.items():
                with self.subTest(name=name):
                    body = json.loads(json.dumps(original))
                    body.update(mutation)
                    write_sealed(menu_path, body)
                    with self.assertRaises(ValueError):
                        load_public_menu(
                            menu_path,
                            task_id="repo__one",
                            repo="org/repo",
                            base_commit="abc123",
                            source_exact_sha256=exact_tree_snapshot(repo)["sha256"],
                        )

    def test_no_guidance_and_placebo_are_distinct_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            menu_root = self._public_menu(root, repo)
            runner = DecisionMenuRunner(
                model=FakeMenuModel(),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                output_root=root / "runs",
                public_menu_root=menu_root,
            )
            no_guidance = runner.run(self._task(repo), DecisionMenuConfig(arm="N0"))
            placebo = runner.run(
                self._task(repo), DecisionMenuConfig(arm="P_PLACEBO")
            )
            self.assertIsNone(no_guidance["initial_decision_note"])
            self.assertFalse(no_guidance["retrieval_decision"]["reconsider"])
            self.assertIsNotNone(placebo["initial_decision_note"])
            self.assertTrue(placebo["retrieval_decision"]["reconsider"])
            self.assertFalse(placebo["retrieval_decision"]["retrieve"])
            self.assertIsNone(placebo["evidence"])
            self.assertIsNotNone(placebo["reconsideration_decision_note"])

    def test_private_label_is_post_inference_and_public_receipt_hides_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            runner = DecisionMenuRunner(
                model=FakeMenuModel(),
                model_key="fake",
                model_entry={"repository": "fake/model", "revision": "rev"},
                output_root=root / "runs",
                public_menu_root=self._public_menu(root, repo),
            )
            actor = runner.run(self._task(repo), DecisionMenuConfig(arm="P_ALWAYS"))
            actor_paths = list((root / "runs").rglob("actor_result.json"))
            self.assertEqual(len(actor_paths), 1)
            # Make the private target whichever path label B maps to.  The
            # actor artifact was already sealed before this label exists.
            gold_path = next(
                row["path"] for row in actor["menu"]["candidates"] if row["label"] == "B"
            )
            private_data = root / "private.json"
            private_data.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": "repo__one",
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "patch": f"diff --git a/{gold_path} b/{gold_path}\n--- a/{gold_path}\n+++ b/{gold_path}\n",
                        }
                    ]
                )
            )
            private = build_private_label(
                private_data=private_data,
                task_id="repo__one",
                output_root=root / "protected",
            )
            evaluation_path = root / "evaluation.json"
            evaluation = evaluate_actor_result(
                actor_result_path=actor_paths[0],
                private_label_path=root / "protected" / "repo__one" / "private_localization.json",
                output_path=evaluation_path,
            )
            self.assertFalse(evaluation["initial_correct"])
            self.assertTrue(evaluation["final_correct"])
            self.assertEqual(evaluation["correctness_delta"], 1)
            self.assertNotIn(gold_path, json.dumps(evaluation))
            self.assertEqual(private["gold_modified_paths"], [gold_path])

    def test_private_builder_publishes_outcome_blind_top5_with_one_gold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            actor = self._task(repo).actor
            private_data = root / "private.json"
            private_data.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": "repo__one",
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "patch": (
                                "diff --git a/beta.py b/beta.py\n"
                                "--- a/beta.py\n+++ b/beta.py\n"
                                "diff --git a/zeta.py b/zeta.py\n"
                                "--- a/zeta.py\n+++ b/zeta.py\n"
                            ),
                        }
                    ]
                )
            )
            public, private = build_private_item(
                private_data=private_data,
                actor_task=actor,
                public_menu_root=root / "public",
                private_root=root / "protected",
            )
            public_paths = {row["path"] for row in public["candidates"]}
            outcome_blind = rank_candidate_files(
                repo,
                actor["problem_statement"],
                task_id=actor["task_id"],
            )
            self.assertEqual(public["candidates"], outcome_blind["candidates"])
            all_gold = set(private["all_gold_modified_paths"])
            self.assertEqual(len(public_paths), 5)
            self.assertEqual(len(public_paths & all_gold), 1)
            self.assertEqual(
                next(
                    row["path"]
                    for row in public["candidates"]
                    if row["label"] == private["canonical_gold_label"]
                ),
                private["canonical_gold_path"],
            )
            serialized_public = json.dumps(public)
            self.assertNotIn("canonical_gold", serialized_public)
            self.assertTrue(private["other_gold_paths_excluded_from_distractors"])
            self.assertTrue(private["public_top5_frozen_before_private_patch_read"])
            diagnostics = json.loads(
                (root / "protected" / "repo__one" / "public_retrieval_diagnostics.json").read_text()
            )
            self.assertEqual(
                diagnostics["artifact_sha256"],
                public["construction_diagnostics_artifact_sha256"],
            )
            self.assertFalse(diagnostics["private_gold_marker_present"])
            self.assertTrue(
                all(
                    all("gold" not in key for key in row)
                    for row in diagnostics["candidate_diagnostics"]
                )
            )
            self.assertEqual(len(diagnostics["candidate_diagnostics"]), 5)
            self.assertEqual(
                diagnostics["artifact_baseline_feature_contract"],
                [
                    "public_retrieval_rank",
                    "public_retrieval_score",
                    "matched_public_term_count",
                    "path_role",
                    "suffix",
                    "depth_bucket",
                    "size_bucket",
                ],
            )
            self.assertEqual(
                set(diagnostics["candidate_diagnostics"][0]),
                {
                    "label",
                    "path",
                    "public_retrieval_rank",
                    "public_retrieval_score",
                    "matched_public_term_count",
                    "path_role",
                    "suffix",
                    "depth_bucket",
                    "size_bucket",
                },
            )

    def test_private_builder_refuses_zero_gold_top5_without_public_menu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            actor = self._task(repo).actor
            private_data = root / "private.json"
            private_data.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": "repo__one",
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "patch": (
                                "diff --git a/zeta.py b/zeta.py\n"
                                "--- a/zeta.py\n+++ b/zeta.py\n"
                            ),
                        }
                    ]
                )
            )
            with self.assertRaisesRegex(
                MenuCoverageUnavailable,
                "public_top5_contains_zero_gold_source_paths",
            ):
                build_private_item(
                    private_data=private_data,
                    actor_task=actor,
                    public_menu_root=root / "public",
                    private_root=root / "protected",
                )
            self.assertFalse((root / "public" / "repo__one.json").exists())
            failure = json.loads(
                (root / "protected" / "repo__one" / "coverage_failure.json").read_text()
            )
            self.assertEqual(
                failure["reason_code"],
                "public_top5_contains_zero_gold_source_paths",
            )
            self.assertFalse(failure["candidate_replacement_after_gold_check"])

    def test_private_builder_refuses_multiple_gold_top5(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            actor = self._task(repo).actor
            private_data = root / "private.json"
            private_data.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": "repo__one",
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "patch": (
                                "diff --git a/beta.py b/beta.py\n"
                                "--- a/beta.py\n+++ b/beta.py\n"
                                "diff --git a/gamma.py b/gamma.py\n"
                                "--- a/gamma.py\n+++ b/gamma.py\n"
                            ),
                        }
                    ]
                )
            )
            with self.assertRaisesRegex(
                MenuCoverageUnavailable,
                "public_top5_contains_multiple_gold_source_paths",
            ):
                build_private_item(
                    private_data=private_data,
                    actor_task=actor,
                    public_menu_root=root / "public",
                    private_root=root / "protected",
                )

    def test_rank_matched_builder_is_separate_strict_and_salt_committed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            for index in range(16):
                (repo / f"module_{index}.py").write_text(
                    f"def helper_{index}():\n    return {index}\n"
                )
            (repo / "gold.py").write_text(
                "class FilteredRelation:\n    select_related = True\n"
            )
            actor = self._task(repo).actor
            private_data = root / "private.json"
            private_data.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": "repo__one",
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "patch": (
                                "diff --git a/gold.py b/gold.py\n"
                                "--- a/gold.py\n+++ b/gold.py\n"
                            ),
                        }
                    ]
                )
            )
            public, private = build_private_rank_matched_item(
                private_data=private_data,
                actor_task=actor,
                public_menu_root=root / "public_rank_matched",
                private_root=root / "protected_rank_matched",
            )
            second_public, second_private = build_private_rank_matched_item(
                private_data=private_data,
                actor_task=actor,
                public_menu_root=root / "public_rank_matched",
                private_root=root / "protected_rank_matched",
            )
            self.assertEqual(public, second_public)
            self.assertEqual(private, second_private)
            self.assertEqual(public["construction"], RANK_MATCHED_MENU_CONSTRUCTION)
            self.assertEqual(
                public["construction_conditioning"],
                "explicitly_gold_conditioned_rank_matched",
            )
            self.assertEqual(len(public["candidates"]), 5)
            self.assertTrue(all(set(row) == {"label", "path"} for row in public["candidates"]))
            self.assertEqual(private["canonical_gold_path"], "gold.py")
            self.assertGreaterEqual(private["non_gold_exact_stratum_count"], 12)
            self.assertFalse(private["salts_disclosed_to_actor"])
            self.assertEqual(
                len(public["rank_matched_design"]["distractor_salt_commitment_sha256"]),
                64,
            )
            loaded = load_public_menu(
                root / "public_rank_matched" / "repo__one.json",
                task_id="repo__one",
                repo="org/repo",
                base_commit="abc123",
                source_exact_sha256=public["source_exact_sha256"],
                expected_construction=RANK_MATCHED_MENU_CONSTRUCTION,
            )
            self.assertEqual(loaded["artifact_sha256"], public["artifact_sha256"])
            diagnostics = json.loads(
                (
                    root
                    / "protected_rank_matched"
                    / "repo__one"
                    / "rank_matched_public_retrieval_diagnostics.json"
                ).read_text()
            )
            self.assertFalse(diagnostics["private_gold_marker_present"])
            self.assertTrue(
                all(
                    all("gold" not in key for key in row)
                    for row in diagnostics["candidate_diagnostics"]
                )
            )

    def test_rank_matched_builder_fails_without_twelve_exact_distractors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            make_repo(repo)
            actor = self._task(repo).actor
            private_data = root / "private.json"
            private_data.write_text(
                json.dumps(
                    [
                        {
                            "instance_id": "repo__one",
                            "repo": "org/repo",
                            "base_commit": "abc123",
                            "patch": (
                                "diff --git a/beta.py b/beta.py\n"
                                "--- a/beta.py\n+++ b/beta.py\n"
                            ),
                        }
                    ]
                )
            )
            with self.assertRaisesRegex(
                MenuCoverageUnavailable,
                "fewer_than_12_non_gold_files",
            ):
                build_private_rank_matched_item(
                    private_data=private_data,
                    actor_task=actor,
                    public_menu_root=root / "public_rank_matched",
                    private_root=root / "protected_rank_matched",
                )


if __name__ == "__main__":
    unittest.main()
