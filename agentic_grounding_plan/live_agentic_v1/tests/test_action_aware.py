"""Unit tests for the action-aware factual-acquisition extension."""

from __future__ import annotations

import copy

import pytest

from agentic_grounding_plan.live_agentic_v1.action_aware.evaluation import summarize
from agentic_grounding_plan.live_agentic_v1.action_aware.policies import frozen_policy_paths
from agentic_grounding_plan.live_agentic_v1.action_aware.prompts import (
    MENU_LABELS,
    final_choice_messages,
)
from agentic_grounding_plan.live_agentic_v1.action_aware.retrieval import (
    read_candidate_evidence,
)
from agentic_grounding_plan.live_agentic_v1.action_aware.scoring import (
    score_token_matched_evidence_pair,
)
from agentic_grounding_plan.live_agentic_v1.action_aware.typed_decisions import (
    typed_need_source_decisions,
)
from agentic_grounding_plan.live_agentic_v1.core.artifacts import object_sha256


MENU = {
    "candidates": [
        {"label": label, "path": f"src/file_{index}.py"}
        for index, label in enumerate(MENU_LABELS)
    ],
    "query_terms": ["widget", "failure"],
}


class _CharacterTokenizer:
    all_special_ids: list[int] = []
    eos_token_ids: list[int] = []
    bos_token_id = None
    eos_token_id = None
    pad_token_id = None
    unk_token_id = None

    @staticmethod
    def encode(text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]

    @staticmethod
    def decode(tokens):
        return "".join(chr(int(token)) for token in tokens)


class _FixedPromptModel:
    def __init__(self):
        self.tokenizer = _CharacterTokenizer()

    @staticmethod
    def _render(messages):
        text = "\n".join(
            f"{message['role']}::{message['content']}" for message in messages
        )
        return [ord(character) for character in text]

    def render_prompt_tokens(self, messages):
        prompt = self._render(messages)
        return {
            "prompt_token_ids": prompt,
            "prompt_token_count": len(prompt),
            "prompt_sha256": object_sha256(prompt),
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
        del forbidden_strings
        assert completions == {label: label for label in MENU_LABELS}
        probabilities = {
            label: value
            for label, value in zip(MENU_LABELS, (0.30, 0.25, 0.20, 0.15, 0.10))
        }
        validation = self._render(validation_messages)
        return {
            "normalized_sequence_probabilities": probabilities,
            "normalized_sequence_logprobs": {
                label: __import__("math").log(value)
                for label, value in probabilities.items()
            },
            "details": {
                label: {
                    "text": label,
                    "token_count": 1,
                    "token_ids": [ord(label)],
                    "tokenization": {"contextual_prompt_prefix_exact": True},
                }
                for label in MENU_LABELS
            },
            "prompt_sha256": object_sha256(list(prompt_token_ids)),
            "validation_prompt_sha256": object_sha256(validation),
            "prompt_token_count": len(prompt_token_ids),
            "label_validation_receipt_sha256": object_sha256(validation_messages),
            "prompt_binding_receipt_sha256": (
                None
                if prompt_binding_receipt is None
                else prompt_binding_receipt["receipt_sha256"]
            ),
            "fixed_prompt_token_ids_persisted": False,
        }


class _BinaryLabelPriorModel:
    """Expose a fixed A-over-B token prior to test label-swap cancellation."""

    @staticmethod
    def score_completions(messages, completions):
        assert completions == {"A": "A", "B": "B"}
        probabilities = {"A": 0.8, "B": 0.2}
        return {
            "normalized_sequence_probabilities": probabilities,
            "normalized_sequence_logprobs": {
                label: __import__("math").log(value)
                for label, value in probabilities.items()
            },
            "details": {
                label: {
                    "text": label,
                    "token_count": 1,
                    "token_ids": [ord(label)],
                    "tokenization": {"contextual_prompt_prefix_exact": True},
                }
                for label in ("A", "B")
            },
            "prompt_sha256": object_sha256(messages),
            "prompt_token_count": sum(len(row["content"]) for row in messages),
        }

def test_prompt_separates_initial_and_inspected_paths():
    messages = final_choice_messages(
        "Widget failure",
        MENU,
        initial_note="I first suspect file zero.",
        initial_path="src/file_0.py",
        inspected_path="src/file_1.py",
        evidence="def relevant_widget(): pass",
    )
    text = messages[-1]["content"]
    assert "Initial proposed path: src/file_0.py" in text
    assert "File inspected after that decision: src/file_1.py" in text
    assert "not automatically correct" in text


def test_token_matched_pair_covers_arbitrary_candidate():
    pair = score_token_matched_evidence_pair(
        _FixedPromptModel(),
        "Widget failure",
        MENU,
        initial_note="I first suspect file zero.",
        initial_path="src/file_0.py",
        inspected_path="src/file_3.py",
        evidence="def relevant_widget(): pass\n",
    )
    assert pair["inspected_path"] == "src/file_3.py"
    assert pair["all_prompt_token_counts_exactly_matched"] is True
    assert len(pair["rotation_receipts"]) == 5
    for receipt in pair["rotation_receipts"]:
        assert receipt["real_prompt_token_count"] == receipt["neutral_prompt_token_count"]
        assert receipt["real_prompt_sha256"] != receipt["neutral_prompt_sha256"]
    assert sum(pair["real_evidence_decision"]["path_probabilities"].values()) == pytest.approx(1)
    assert sum(pair["neutral_control_decision"]["path_probabilities"].values()) == pytest.approx(1)


def test_frozen_policies_use_only_initial_logits_and_stable_hash():
    initial = {
        "path_probabilities": {
            "src/file_0.py": 0.50,
            "src/file_1.py": 0.25,
            "src/file_2.py": 0.15,
            "src/file_3.py": 0.07,
            "src/file_4.py": 0.03,
        }
    }
    first = frozen_policy_paths(initial, task_id="task", model_key="model")
    second = frozen_policy_paths(copy.deepcopy(initial), task_id="task", model_key="model")
    assert first == second
    assert first["top1_selected_file"] == "src/file_0.py"
    assert first["runner_up_logit"] == "src/file_1.py"
    assert first["least_likely_logit_control"] == "src/file_4.py"


def test_typed_need_source_factorization_cancels_binary_label_prior():
    source = {
        "choice_path": "src/file_0.py",
        "path_probabilities": {
            f"src/file_{index}.py": value
            for index, value in enumerate((0.5, 0.2, 0.15, 0.1, 0.05))
        },
    }
    typed = typed_need_source_decisions(
        _BinaryLabelPriorModel(),
        "Widget failure",
        MENU,
        initial_note="The parser path is the leading candidate.",
        source_decision=source,
    )
    need = typed["need_decision"]
    assert need["probability_need_evidence"] == pytest.approx(0.5)
    assert need["probability_commit_now"] == pytest.approx(0.5)
    assert len(need["rotation_receipts"]) == 2
    combined = typed["combined_stop_read_decision"]["action_probabilities"]
    assert sum(combined.values()) == pytest.approx(1)
    assert combined["STOP"] == pytest.approx(0.5)
    assert combined["src/file_0.py"] == pytest.approx(0.25)


def test_multi_window_retrieval_covers_separated_query_hits(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    target = source / "candidate.py"
    target.write_text(
        "\n".join(
            ["intro"] * 10
            + ["def parse_widget_failure():"]
            + ["    pass"] * 30
            + ["class OtherWidget:"]
            + ["    pass"] * 30
            + ["raise ValueError('widget failure')"]
            + ["tail"] * 10
        )
        + "\n"
    )
    before = target.read_bytes()
    evidence = read_candidate_evidence(
        source,
        "candidate.py",
        ("widget", "failure", "valueerror"),
        max_chars=10_000,
        max_windows=3,
        radius=3,
    )
    assert len(evidence["windows"]) >= 2
    assert "parse_widget_failure" in evidence["output"]
    assert "ValueError('widget failure')" in evidence["output"]
    assert target.read_bytes() == before


def _evaluation(task_id, baseline, top1_real, top1_neutral, oracle_real):
    branches = []
    for index in range(5):
        branches.append(
            {
                "candidate_index": index,
                "inspected_canonical_path": index == 2,
                "initial_path_probability": 0.4 - index * 0.05,
                "real": {
                    "correct": oracle_real if index == 2 else top1_real if index == 0 else False,
                    "canonical_probability_mass": 0.5 if index == 2 else 0.2,
                },
                "neutral": {
                    "correct": top1_neutral if index == 0 else False,
                    "canonical_probability_mass": 0.2,
                },
            }
        )
    return {
        "artifact_sha256": object_sha256(task_id),
        "task_id": task_id,
        "model_key": "gemma3-1b",
        "split": "fit",
        "initial": {"correct": baseline, "canonical_probability_mass": 0.2},
        "candidate_branches": branches,
        "policies": {
            "top1_selected_file": {
                "real": {"correct": top1_real},
                "neutral": {"correct": top1_neutral},
            }
        },
        "oracle_diagnostics": {
            "any_real_single_file_branch_correct": oracle_real or top1_real,
            "any_neutral_single_file_branch_correct": top1_neutral,
        },
    }


def test_summary_separates_policy_gain_from_oracle_headroom():
    summary = summarize(
        [
            _evaluation("one", False, True, False, True),
            _evaluation("two", True, False, False, True),
        ]
    )
    assert summary["baseline_accuracy"] == pytest.approx(0.5)
    assert summary["policies"]["top1_selected_file"]["real_accuracy"] == pytest.approx(0.5)
    assert summary["policies"]["top1_selected_file"]["real_minus_neutral"] == pytest.approx(0.5)
    assert summary["oracle_single_file"]["real_any_correct_accuracy"] == pytest.approx(1.0)
    assert summary["oracle_single_file"]["real_minus_baseline_headroom"] == pytest.approx(0.5)
