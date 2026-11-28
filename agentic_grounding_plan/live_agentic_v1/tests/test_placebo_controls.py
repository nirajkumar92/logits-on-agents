"""Tests for exact-token placebo-ablation construction."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

try:
    from ..analysis.placebo_ablation import _control_registry, _policy_summary
    from ..controls.placebo import (
        ControlSpec,
        build_compatible_control_prompt,
        construct_control_span,
        replacement_span,
    )
    from ..models.mlx_adapter import ACTION_CLASS_MAP, NativeLogitMLXModel
    from ..runtime.placebo_singleton_runner import (
        SAME_REPOSITORY_SCOPE,
        _same_repository_donor_ids,
        _singleton_specs,
    )
except ImportError:  # pragma: no cover - direct unittest discovery.
    from agentic_grounding_plan.live_agentic_v1.analysis.placebo_ablation import (
        _control_registry,
        _policy_summary,
    )
    from agentic_grounding_plan.live_agentic_v1.controls.placebo import (
        ControlSpec,
        build_compatible_control_prompt,
        construct_control_span,
        replacement_span,
    )
    from agentic_grounding_plan.live_agentic_v1.models.mlx_adapter import (
        ACTION_CLASS_MAP,
        NativeLogitMLXModel,
    )
    from agentic_grounding_plan.live_agentic_v1.runtime.placebo_singleton_runner import (
        SAME_REPOSITORY_SCOPE,
        _same_repository_donor_ids,
        _singleton_specs,
    )


class FakeTokenizer:
    eos_token_ids = {0}
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        rendered = "|".join(
            f"{message['role']}={message['content']}" for message in messages
        )
        if add_generation_prompt:
            rendered += "|assistant="
        return [ord(character) for character in rendered] if tokenize else rendered

    @staticmethod
    def decode(ids):
        return "".join(chr(int(identifier)) for identifier in ids)

    @staticmethod
    def encode(text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]

    @staticmethod
    def convert_ids_to_tokens(identifier):
        return chr(identifier)


def stub_model():
    model = NativeLogitMLXModel.__new__(NativeLogitMLXModel)
    model.tokenizer = FakeTokenizer()
    model.config = SimpleNamespace(max_context_tokens=8192)
    model._completion_prefix_context = lambda prompt: (None, None)
    model._completion_logprob_from_context = (
        lambda first, cache, completion: -float(completion[0] - ord("A"))
    )
    return model


class PlaceboControlTests(unittest.TestCase):
    def setUp(self):
        self.model = stub_model()
        self.real_messages = [
            {"role": "system", "content": "choose A-E"},
            {
                "role": "user",
                "content": "<repository_evidence>TargetSymbol = 7</repository_evidence>",
            },
        ]
        self.empty_messages = [
            {"role": "system", "content": "choose A-E"},
            {
                "role": "user",
                "content": "<repository_evidence></repository_evidence>",
            },
        ]
        self.real = self.model.render_prompt_tokens(self.real_messages)
        self.empty = self.model.render_prompt_tokens(self.empty_messages)
        self.span = replacement_span(
            self.real["prompt_token_ids"], self.empty["prompt_token_ids"]
        )

    def test_all_control_families_preserve_exact_span_length(self):
        specs = (
            ControlSpec("neutral", "neutral_tokens", 101),
            ControlSpec("shuffle", "evidence_token_shuffle", 202),
            ControlSpec(
                "code", "realistic_code", 303, donor_scope="different_repository"
            ),
        )
        for spec in specs:
            donor = "def unrelated(value):\n    return value + 1\n" if spec.family == "realistic_code" else None
            receipt = {"donor_task_id": "other"} if donor else None
            constructed = construct_control_span(
                spec,
                self.model.tokenizer,
                real_span_token_ids=self.span["real_span_token_ids"],
                namespace="target-task",
                forbidden_strings=["TargetSymbol"],
                donor_text=donor,
                donor_receipt=receipt,
            )
            self.assertEqual(
                len(constructed["control_span_token_ids"]),
                self.span["real_span_count"],
            )
            self.assertFalse(
                constructed["compact_construction_receipt"][
                    "full_control_span_token_ids_persisted"
                ]
            )

    def test_shuffle_preserves_multiset_but_changes_order(self):
        constructed = construct_control_span(
            ControlSpec("shuffle", "evidence_token_shuffle", 1101),
            self.model.tokenizer,
            real_span_token_ids=self.span["real_span_token_ids"],
            namespace="target-task",
        )
        shuffled = constructed["control_span_token_ids"]
        self.assertEqual(sorted(shuffled), sorted(self.span["real_span_token_ids"]))
        self.assertNotEqual(shuffled, self.span["real_span_token_ids"])

    def test_control_prompt_passes_sealed_fixed_prompt_scorer(self):
        spec = ControlSpec("neutral", "neutral_tokens", 505)
        constructed = construct_control_span(
            spec,
            self.model.tokenizer,
            real_span_token_ids=self.span["real_span_token_ids"],
            namespace="target-task",
            forbidden_strings=["TargetSymbol"],
        )
        bound = build_compatible_control_prompt(
            self.model.tokenizer,
            self.real["prompt_token_ids"],
            self.empty["prompt_token_ids"],
            constructed["control_span_token_ids"],
            spec=spec,
            compact_construction_receipt=constructed[
                "compact_construction_receipt"
            ],
        )
        score = self.model.score_fixed_prompt_completions(
            bound["control_prompt_token_ids"],
            validation_messages=self.real_messages,
            completions={label: label for label in ACTION_CLASS_MAP},
            prompt_binding_receipt=bound["scorer_compatibility_receipt"],
            forbidden_strings=[],
        )
        self.assertEqual(
            score["prompt_token_count"], self.real["prompt_token_count"]
        )
        self.assertEqual(
            score["prompt_sha256"], bound["compact_receipt"]["control_prompt_sha256"]
        )
        self.assertFalse(score["fixed_prompt_token_ids_persisted"])

    def test_singleton_runner_omits_only_impossible_control(self):
        specs = _singleton_specs()
        self.assertEqual(len(specs), 9)
        self.assertFalse(
            any(spec.donor_scope == SAME_REPOSITORY_SCOPE for spec in specs)
        )

    def test_same_repository_donor_detection(self):
        target = {"task_id": "target", "repo": "one/repo"}
        actors = {
            "target": {
                "artifact": target | {"evidence": {"output": "target code"}}
            },
            "cross": {
                "artifact": {
                    "task_id": "cross",
                    "repo": "other/repo",
                    "evidence": {"output": "cross code"},
                }
            },
        }
        self.assertEqual(_same_repository_donor_ids(target, actors), [])
        actors["same"] = {
            "artifact": {
                "task_id": "same",
                "repo": "one/repo",
                "evidence": {"output": "same repo code"},
            }
        }
        self.assertEqual(_same_repository_donor_ids(target, actors), ["same"])

    def test_analysis_uses_control_specific_denominators(self):
        common_spec = {
            "control_id": "neutral",
            "family": "neutral_tokens",
            "seed": 1,
            "donor_scope": None,
        }
        same_spec = {
            "control_id": "same_repo",
            "family": "realistic_code",
            "seed": 2,
            "donor_scope": SAME_REPOSITORY_SCOPE,
        }

        def outcome(correct):
            return {"correct": correct, "canonical_probability_mass": 0.7}

        rows = [
            {
                "task_id": "a",
                "branches": {"initial_no_retrieval": outcome(False)},
                "controls": {
                    "neutral": {"control_spec": common_spec, "outcome": outcome(True)},
                    "same_repo": {"control_spec": same_spec, "outcome": outcome(True)},
                },
            },
            {
                "task_id": "b",
                "branches": {"initial_no_retrieval": outcome(True)},
                "controls": {
                    "neutral": {"control_spec": common_spec, "outcome": outcome(False)}
                },
            },
        ]
        specs, coverage = _control_registry(rows)
        self.assertEqual(set(specs), {"neutral", "same_repo"})
        self.assertEqual(coverage["neutral"]["eligible_issue_count"], 2)
        self.assertEqual(coverage["same_repo"]["eligible_issue_count"], 1)
        self.assertEqual(coverage["same_repo"]["missing_task_ids"], ["b"])
        summary = _policy_summary(
            rows, branch="same_repo", triggered={"a", "b"}
        )
        self.assertEqual(summary["issue_count"], 1)
        self.assertEqual(summary["excluded_issue_count"], 1)
        self.assertEqual(summary["trigger_count"], 1)


if __name__ == "__main__":
    unittest.main()
