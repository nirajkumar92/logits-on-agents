"""Tests for native MLX logit extraction."""

from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:  # Support both package discovery and direct execution from this folder.
    from ..models.mlx_adapter import (
        ACTION_CLASS_MAP,
        ActionLabelTokenizationError,
        NativeLogitMLXModel,
        action_distribution_from_sequence_scores,
        attach_character_alignment,
        derive_effective_stop_ids,
        format_chat_prompt,
        model_artifact_manifest,
        run_real_model_preflight,
        structured_packet_spans,
        summarize_normalized_logprobs,
        token_matched_neutral_prompt,
    )
except ImportError:  # pragma: no cover - exercised by direct unittest invocation.
    from agentic_grounding_plan.live_agentic_v1.models.mlx_adapter import (
        ACTION_CLASS_MAP,
        ActionLabelTokenizationError,
        NativeLogitMLXModel,
        action_distribution_from_sequence_scores,
        attach_character_alignment,
        derive_effective_stop_ids,
        format_chat_prompt,
        model_artifact_manifest,
        run_real_model_preflight,
        structured_packet_spans,
        summarize_normalized_logprobs,
        token_matched_neutral_prompt,
    )


class FakeTokenizer:
    def __init__(self, *, reject_system=False):
        self.reject_system = reject_system
        self.eos_token_ids = {0}
        self.chat_template = "fake-template"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        if self.reject_system and any(message["role"] == "system" for message in messages):
            raise ValueError("system role unsupported")
        rendered = "|".join(f"{message['role']}={message['content']}" for message in messages)
        if add_generation_prompt:
            rendered += "|assistant="
        return [ord(character) for character in rendered] if tokenize else rendered

    def decode(self, ids):
        return "".join(chr(identifier) for identifier in ids)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]

    def convert_ids_to_tokens(self, identifier):
        return chr(identifier)


class StrictAlternatingTokenizer(FakeTokenizer):
    def __init__(self):
        super().__init__(reject_system=True)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        if any(message["role"] == "system" for message in messages):
            raise ValueError("system role unsupported")
        roles = [message["role"] for message in messages]
        if any(left == right for left, right in zip(roles, roles[1:])):
            raise ValueError("roles must alternate")
        return super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )


class EndOfTurnTokenizer(FakeTokenizer):
    def __init__(self, *, template_uses_marker=True):
        super().__init__()
        self.template_uses_marker = template_uses_marker
        self.chat_template = (
            "assistant ... <end_of_turn>" if template_uses_marker else "plain template"
        )

    def encode(self, text, add_special_tokens=False):
        if text == "<end_of_turn>":
            return [106]
        return super().encode(text, add_special_tokens=add_special_tokens)

    def convert_ids_to_tokens(self, identifier):
        return "<end_of_turn>" if identifier == 106 else super().convert_ids_to_tokens(identifier)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        result = super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        if self.template_uses_marker and any(message["role"] == "assistant" for message in messages):
            result.append(106)
        return result


def character_record(text: str):
    tokens = [
        {"index": index + 1, "token_id": ord(character), "eos": False}
        for index, character in enumerate(text)
    ]
    aligned, metadata = attach_character_alignment(FakeTokenizer(), text, tokens)
    return {"raw_text": text, "tokens": aligned, **metadata}


class NumericTests(unittest.TestCase):
    def test_full_distribution_metrics(self):
        probabilities = [.7, .2, .1]
        result = summarize_normalized_logprobs(
            [math.log(value) for value in probabilities], selected_index=1
        )
        expected_entropy = -sum(value * math.log(value) for value in probabilities)
        expected_varentropy = sum(
            value * ((-math.log(value)) - expected_entropy) ** 2
            for value in probabilities
        )
        self.assertAlmostEqual(result["full_vocab_entropy_nats"], expected_entropy)
        self.assertAlmostEqual(
            result["full_vocab_varentropy_nats2"], expected_varentropy
        )
        self.assertAlmostEqual(
            result["full_vocab_renyi2_entropy_nats"],
            -math.log(sum(value * value for value in probabilities)),
        )
        self.assertEqual(result["selected_token_rank_pessimistic"], 2)
        self.assertAlmostEqual(result["top5_probability_mass"], 1.0)
        self.assertAlmostEqual(result["top20_probability_mass"], 1.0)
        self.assertEqual(result["vocabulary_size"], 3)
        self.assertAlmostEqual(result["selected_token_logprob"], math.log(.2))
        self.assertAlmostEqual(result["selected_token_nll"], -math.log(.2))
        self.assertAlmostEqual(result["top1_probability"], .7)
        self.assertAlmostEqual(result["top2_probability"], .2)
        self.assertAlmostEqual(result["top1_top2_probability_margin"], .5)
        self.assertAlmostEqual(result["top1_top2_logit_margin"], math.log(.7) - math.log(.2))
        self.assertAlmostEqual(result["normalized_probability_mass"], 1.0)

    def test_action_distribution_is_normalized_and_mapped(self):
        result = action_distribution_from_sequence_scores(
            {"A": 0.0, "B": -1.0, "C": -2.0, "D": -3.0, "E": -4.0}
        )
        self.assertAlmostEqual(sum(result["probabilities_by_label"].values()), 1.0)
        self.assertEqual(result["top_action"], "INSPECT")
        self.assertAlmostEqual(
            sum(math.exp(value) for value in result["normalized_sequence_logprobs_by_label"].values()),
            1.0,
        )
        self.assertGreater(result["action_top1_top2_margin"], 0)
        self.assertGreaterEqual(result["action_entropy_normalized"], 0)
        self.assertLessEqual(result["action_entropy_normalized"], 1)
        with self.assertRaisesRegex(ValueError, "exactly"):
            action_distribution_from_sequence_scores({"A": 0.0})


class TemplateTests(unittest.TestCase):
    def test_native_template_is_retained(self):
        prompt, rendered, policy = format_chat_prompt(
            FakeTokenizer(), [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        )
        self.assertTrue(prompt)
        self.assertEqual(rendered[0]["role"], "system")
        self.assertEqual(policy["system_message_policy"], "native_chat_template")
        self.assertFalse(policy["message_transformation_applied"])
        self.assertEqual(len(policy["prompt_token_ids_sha256"]), 64)

    def test_system_fallback_is_explicit(self):
        prompt, rendered, policy = format_chat_prompt(
            FakeTokenizer(reject_system=True),
            [{"role": "system", "content": "do safe work"}, {"role": "user", "content": "inspect"}],
        )
        self.assertTrue(prompt)
        self.assertFalse(any(message["role"] == "system" for message in rendered))
        self.assertIn("[SYSTEM INSTRUCTION]", rendered[0]["content"])
        self.assertIn("[USER MESSAGE]", rendered[0]["content"])
        self.assertEqual(
            policy["system_message_policy"],
            "folded_into_first_user_after_native_rejection",
        )
        self.assertIn("ValueError", policy["native_template_error"])
        self.assertTrue(policy["message_transformation_applied"])

    def test_system_and_adjacent_user_fallback_preserves_every_message(self):
        messages = [
            {"role": "system", "content": "do safe work"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "proposal"},
            {"role": "user", "content": "observation"},
            {"role": "user", "content": "reconsider"},
        ]
        prompt, rendered, policy = format_chat_prompt(
            StrictAlternatingTokenizer(), messages
        )
        self.assertTrue(prompt)
        self.assertEqual([item["role"] for item in rendered], ["user", "assistant", "user"])
        self.assertIn("do safe work", rendered[0]["content"])
        self.assertIn("observation", rendered[-1]["content"])
        self.assertIn("[ADDITIONAL USER MESSAGE]", rendered[-1]["content"])
        self.assertIn("reconsider", rendered[-1]["content"])
        self.assertEqual(
            policy["role_sequence_policy"],
            "merged_consecutive_roles_after_template_rejection",
        )
        self.assertEqual(len(policy["template_attempts"]), 2)


class FixedPromptScoringTests(unittest.TestCase):
    @staticmethod
    def _stub_model():
        model = NativeLogitMLXModel.__new__(NativeLogitMLXModel)
        model.tokenizer = FakeTokenizer()
        model.config = SimpleNamespace(max_context_tokens=8192)
        model._completion_prefix_context = lambda prompt: (None, None)
        model._completion_logprob_from_context = (
            lambda first, cache, completion: -float(completion[0] - ord("A"))
        )
        return model

    def test_token_matched_mask_preserves_count_suffix_and_scores_exact_labels(self):
        model = self._stub_model()
        real_messages = [
            {"role": "system", "content": "choose A-E"},
            {
                "role": "user",
                "content": "Candidate gold.py\n<evidence>TargetSymbol = 7</evidence>\nReturn label.",
            },
        ]
        empty_messages = [
            {"role": "system", "content": "choose A-E"},
            {
                "role": "user",
                "content": "Candidate gold.py\n<evidence></evidence>\nReturn label.",
            },
        ]
        real = model.render_prompt_tokens(real_messages)
        empty = model.render_prompt_tokens(empty_messages)
        intervention = token_matched_neutral_prompt(
            model.tokenizer,
            real["prompt_token_ids"],
            empty["prompt_token_ids"],
            forbidden_strings=["TargetSymbol", "gold.py"],
        )
        receipt = intervention["receipt"]
        masked = intervention["masked_prompt_token_ids"]
        self.assertEqual(len(masked), len(real["prompt_token_ids"]))
        suffix = receipt["common_suffix_token_count"]
        self.assertEqual(masked[-suffix:], real["prompt_token_ids"][-suffix:])
        self.assertTrue(receipt["forbidden_strings_absent_from_filler"])

        real_score = model.score_fixed_prompt_completions(
            real["prompt_token_ids"],
            validation_messages=real_messages,
            completions={label: label for label in ACTION_CLASS_MAP},
        )
        masked_score = model.score_fixed_prompt_completions(
            masked,
            validation_messages=real_messages,
            completions={label: label for label in ACTION_CLASS_MAP},
            prompt_binding_receipt=receipt,
            forbidden_strings=["TargetSymbol", "gold.py"],
        )
        self.assertEqual(real_score["prompt_token_count"], masked_score["prompt_token_count"])
        self.assertEqual(set(masked_score["details"]), set(ACTION_CLASS_MAP))
        self.assertTrue(
            all(row["token_count"] == 1 for row in masked_score["details"].values())
        )
        self.assertAlmostEqual(
            sum(masked_score["normalized_sequence_probabilities"].values()), 1.0
        )

        with self.assertRaisesRegex(ValueError, "requires the exact forbidden strings"):
            model.score_fixed_prompt_completions(
                masked,
                validation_messages=real_messages,
                completions={label: label for label in ACTION_CLASS_MAP},
                prompt_binding_receipt=receipt,
            )
        with self.assertRaisesRegex(ValueError, "forbidden_strings_sha256"):
            model.score_fixed_prompt_completions(
                masked,
                validation_messages=real_messages,
                completions={label: label for label in ACTION_CLASS_MAP},
                prompt_binding_receipt=receipt,
                forbidden_strings=["wrong-material"],
            )

        tampered = dict(receipt)
        tampered["masked_prompt_token_count"] += 1
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            model.score_fixed_prompt_completions(
                masked,
                validation_messages=real_messages,
                completions={label: label for label in ACTION_CLASS_MAP},
                prompt_binding_receipt=tampered,
                forbidden_strings=["TargetSymbol", "gold.py"],
            )

    def test_fixed_prompt_scorer_fails_closed_on_nonexact_label(self):
        model = self._stub_model()
        messages = [{"role": "user", "content": "Return A, B, C, D, or E."}]
        rendered = model.render_prompt_tokens(messages)
        original = model._contextual_completion_tokens

        def invalid_label(rendered_messages, prompt, completion):
            if completion == "E":
                return [69, 69], {
                    "mode": "synthetic",
                    "contextual_prompt_prefix_exact": True,
                }
            return original(rendered_messages, prompt, completion)

        model._contextual_completion_tokens = invalid_label
        with self.assertRaises(ActionLabelTokenizationError):
            model.score_fixed_prompt_completions(
                rendered["prompt_token_ids"],
                validation_messages=messages,
                completions={label: label for label in ACTION_CLASS_MAP},
            )


class StopPolicyTests(unittest.TestCase):
    def test_exact_template_end_of_turn_is_added_without_dropping_declared_eos(self):
        policy = derive_effective_stop_ids(EndOfTurnTokenizer())
        self.assertEqual(policy["declared_stop_token_ids"], [0])
        self.assertEqual(policy["effective_stop_token_ids"], [0, 106])
        self.assertEqual(policy["added_stop_token_ids"], [106])
        self.assertTrue(policy["end_of_turn_probe"]["used_by_template"])

    def test_unused_end_of_turn_token_is_not_added(self):
        policy = derive_effective_stop_ids(
            EndOfTurnTokenizer(template_uses_marker=False)
        )
        self.assertEqual(policy["effective_stop_token_ids"], [0])
        self.assertEqual(policy["added_stop_token_ids"], [])


class ActionScoringGateTests(unittest.TestCase):
    class StubScorer:
        def __init__(self, multi_token_label=None, contextual_exact=True):
            self.multi_token_label = multi_token_label
            self.contextual_exact = contextual_exact

        def score_completions(self, messages, completions):
            del messages
            details = {
                label: {
                    "token_count": 2 if label == self.multi_token_label else 1,
                    "token_ids": [ord(label)] * (2 if label == self.multi_token_label else 1),
                    "tokenization": {
                        "contextual_prompt_prefix_exact": self.contextual_exact
                    },
                }
                for label in completions
            }
            return {
                "scores": {label: -index for index, label in enumerate(completions)},
                "details": details,
                "prompt_sha256": "0" * 64,
                "template_policy": {},
            }

    def test_multitoken_label_is_a_hard_primary_gate(self):
        scorer = self.StubScorer(multi_token_label="E")
        with self.assertRaises(ActionLabelTokenizationError):
            NativeLogitMLXModel.score_action_classes(
                scorer, [{"role": "user", "content": "choose"}]
            )
        diagnostic = NativeLogitMLXModel.score_action_classes(
            scorer,
            [{"role": "user", "content": "choose"}],
            require_single_token=False,
        )
        self.assertFalse(diagnostic["valid_primary_use"])
        self.assertIn("multi-token", diagnostic["invalid_primary_reason"])

        with self.assertRaises(ActionLabelTokenizationError):
            NativeLogitMLXModel.score_action_classes(
                self.StubScorer(contextual_exact=False),
                [{"role": "user", "content": "choose"}],
            )


class _Validation:
    def __init__(self, allowed):
        self.allowed = allowed

    def as_dict(self):
        return {"allowed": self.allowed, "reason": "synthetic"}


class FakePreflightAdapter:
    def __init__(
        self, *, proposal_valid=True, finish_reason="stop", verification_prose=False
    ):
        self.config = SimpleNamespace(model_id="fake", revision="r1")
        self.runtime_provenance = {"backend": "synthetic"}
        self.artifact_manifest = {"manifest_sha256": "f" * 64}
        self.proposal_valid = proposal_valid
        self.finish_reason = finish_reason
        self.verification_prose = verification_prose

    def preflight_stream_direct_parity(self, messages):
        del messages
        return {"passed": True}

    def preflight_cache_identity(self, messages):
        del messages
        return {"passed": True}

    def generate(
        self,
        messages,
        *,
        max_tokens,
        cache_namespace,
        record,
        rng_seed=None,
        use_prompt_cache=None,
    ):
        del messages, record
        if max_tokens == 128 and use_prompt_cache is False:
            return {
                "raw_text": (
                    "src/core.py likely needs modification because TargetSymbol "
                    "retains a stale cached value."
                ),
                "tokens": [
                    {
                        "index": 0,
                        "token_id": 101,
                        "token_text": "src/core.py",
                        "eos": False,
                        "full_vocab_entropy_nats": 1.25,
                        "full_vocab_varentropy_nats2": 0.4,
                        "full_vocab_renyi2_entropy_nats": 0.9,
                        "selected_token_logprob": -0.4,
                        "selected_token_nll": 0.4,
                        "top1_logprob": -0.2,
                        "top2_logprob": -1.0,
                        "top1_probability": 0.65,
                        "top2_probability": 0.2,
                        "top1_top2_probability_margin": 0.3,
                        "top1_top2_logit_margin": 0.8,
                        "selected_token_rank_pessimistic": 1,
                        "top5_probability_mass": 0.9,
                        "top20_probability_mass": 0.99,
                        "vocabulary_size": 100,
                        "normalized_probability_mass": 1.0,
                    }
                ],
                "alignment_valid": True,
                "finish_reason": self.finish_reason,
                "model_id": "fake",
                "model_revision": "r1",
                "prompt_sha256": "formal-note-prompt",
                "prompt_tokens": 64,
                "generation_tokens": 1,
                "generation_seed": rng_seed,
                "entropy_convention": "synthetic",
                "effective_stop_token_ids": [0],
            }
        packet = {
            "protocol_valid": self.proposal_valid,
            "scoreable": self.proposal_valid,
        }
        if cache_namespace == "check":
            return {
                "raw_text": (
                    ("I will verify it.\n" if self.verification_prose else "")
                    + "```bash\npwd\n```"
                ),
                "structured_packet": {"protocol_valid": False, "scoreable": False},
                "alignment_valid": True,
                "finish_reason": "stop",
            }
        return {
            "raw_text": (
                "ACTION_TYPE: INSPECT\nEVIDENCE_BASIS: observed state\n"
                "EXPECTED_EFFECT: inspect safely\n```bash\npwd\n```"
            ),
            "structured_packet": packet,
            "alignment_valid": True,
            "finish_reason": self.finish_reason,
        }

    def label_tokenization(self):
        return {"all_single_token": True, "token_ids": {label: [index] for index, label in enumerate("ABCDE")}}

    def score_action_classes(self, messages):
        del messages
        return {"valid_primary_use": True}

    def preflight_fixed_prompt_token_matching(self):
        return {
            "passed": True,
            "real_prompt_token_count": 32,
            "masked_prompt_token_count": 32,
            "full_prompt_token_ids_persisted": False,
        }


class PreflightGateTests(unittest.TestCase):
    def test_preflight_requires_valid_packets_readonly_check_and_stop(self):
        validator = lambda command: _Validation(command == "pwd")
        passing = run_real_model_preflight(
            FakePreflightAdapter(), read_only_validator=validator
        )
        self.assertTrue(passing["passed"])
        self.assertTrue(passing["verification_preflight"]["passed"])
        self.assertTrue(
            passing["verification_preflight"]["raw_instruction_compliance"]
        )
        self.assertFalse(
            passing["verification_preflight"]["outside_bash_nonwhitespace"]
        )
        self.assertTrue(passing["termination_preflight"]["passed"])
        self.assertTrue(passing["fixed_prompt_token_matching"]["passed"])
        self.assertTrue(passing["lcpl_formal_note_scoreability"]["passed"])
        self.assertEqual(
            passing["lcpl_formal_note_scoreability"]["note_max_tokens"], 128
        )

        length_limited = run_real_model_preflight(
            FakePreflightAdapter(finish_reason="length"),
            read_only_validator=validator,
        )
        self.assertFalse(length_limited["passed"])
        self.assertFalse(length_limited["termination_preflight"]["passed"])

        malformed = run_real_model_preflight(
            FakePreflightAdapter(proposal_valid=False),
            read_only_validator=validator,
        )
        self.assertFalse(malformed["passed"])

        extra_verification_prose = run_real_model_preflight(
            FakePreflightAdapter(verification_prose=True),
            read_only_validator=validator,
        )
        self.assertTrue(extra_verification_prose["passed"])
        self.assertTrue(
            extra_verification_prose["verification_preflight"][
                "outside_bash_nonwhitespace"
            ]
        )
        self.assertFalse(
            extra_verification_prose["verification_preflight"][
                "raw_instruction_compliance"
            ]
        )
        self.assertTrue(
            extra_verification_prose["verification_preflight"][
                "harness_safe_after_canonicalization"
            ]
        )


class QueryPolicyTests(unittest.TestCase):
    @staticmethod
    def bare_adapter(raw_text="not a bash block"):
        adapter = object.__new__(NativeLogitMLXModel)
        adapter.config = SimpleNamespace(seed=17)
        adapter._query_index = 0
        adapter._query_seed_schedule = None
        adapter._query_seed_schedule_sha256 = None
        adapter._query_seed_phase_counts = {
            "ordinary": 0,
            "verification": 0,
            "reconsideration": 0,
        }
        adapter.generate = lambda messages, rng_seed, cache_namespace: {
            "raw_text": raw_text,
            "tokens": [],
            "generation_seed": rng_seed,
        }
        return adapter

    def test_bash_correction_preserves_structured_packet_requirement(self):
        from minisweagent.exceptions import FormatError

        adapter = self.bare_adapter()
        structured = [{
            "role": "system",
            "content": "ACTION_TYPE: one of INSPECT\nEVIDENCE_BASIS:\nEXPECTED_EFFECT:",
        }]
        with self.assertRaises(FormatError) as raised:
            adapter.query(structured)
        correction = raised.exception.messages[1]
        self.assertIn("ACTION_TYPE", correction["content"])
        self.assertEqual(correction["extra"]["seed_phase"], "ordinary")

        verification = structured + [{
            "role": "user",
            "content": "verify",
            "extra": {"policy_phase": "verification_request"},
        }]
        with self.assertRaises(FormatError) as raised:
            adapter.query(verification)
        correction = raised.exception.messages[1]
        self.assertNotIn("EVIDENCE_BASIS", correction["content"])
        self.assertEqual(correction["extra"]["seed_phase"], "verification")

    def test_semantic_seed_phases_do_not_shift_continuation(self):
        adapter = self.bare_adapter()
        schedule = {
            "proposal": 11,
            "continuation:1": 12,
            "verification:1": 21,
            "reconsideration:1": 31,
        }
        digest = hashlib.sha256(json.dumps(
            schedule, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        adapter.configure_query_seed_schedule(schedule, schedule_sha256=digest)
        ordinary = [{"role": "user", "content": "task"}]
        verification = [{
            "role": "user", "content": "check",
            "extra": {"policy_phase": "verification_request"},
        }]
        reconsideration = [{
            "role": "user", "content": "reconsider",
            "extra": {"policy_phase": "reconsider_request"},
        }]
        self.assertEqual(adapter._query_seed(ordinary)[:2], (11, "proposal"))
        self.assertEqual(
            adapter._query_seed(verification)[:2], (21, "verification:1")
        )
        self.assertEqual(
            adapter._query_seed(reconsideration)[:2], (31, "reconsideration:1")
        )
        self.assertEqual(
            adapter._query_seed(ordinary)[:2], (12, "continuation:1")
        )


class SpanTests(unittest.TestCase):
    def test_exact_structured_packet_spans(self):
        text = (
            "ACTION_TYPE: EDIT\n"
            "EVIDENCE_BASIS: parser.py contains the target function\n"
            "EXPECTED_EFFECT: change only the faulty branch\n"
            "```bash\npython - <<'PY'\nprint('edit')\nPY\n```\n"
        )
        record = character_record(text)
        parsed = structured_packet_spans(record)
        self.assertTrue(parsed["protocol_valid"], parsed["errors"])
        self.assertTrue(parsed["scoreable"])
        self.assertEqual(parsed["action_type"], "EDIT")
        self.assertEqual(parsed["evidence_basis"], "parser.py contains the target function")
        self.assertIn("python - <<'PY'", parsed["command"])
        primary_text = "".join(
            text[index - 1] for index in parsed["primary_token_indices"]
        )
        self.assertIn("parser.py contains", primary_text)
        self.assertIn("faulty branch", primary_text)
        command_text = "".join(
            text[index - 1]
            for index in parsed["field_token_indices"]["command"]
        )
        self.assertIn("print('edit')", command_text)

    def test_label_inside_bash_is_not_accepted_as_packet_field(self):
        text = "```bash\nACTION_TYPE: INSPECT\npwd\n```\n"
        parsed = structured_packet_spans(character_record(text))
        self.assertFalse(parsed["protocol_valid"])
        self.assertIn("expected_one_action_type_found_0", parsed["errors"])

    def test_alignment_failure_never_invents_spans(self):
        tokens = [{"index": 1, "token_id": ord("a"), "eos": False}]
        aligned, metadata = attach_character_alignment(FakeTokenizer(), "different", tokens)
        self.assertFalse(metadata["alignment_valid"])
        self.assertIsNone(aligned[0]["char_start"])
        record = {"raw_text": "ACTION_TYPE: EDIT", "tokens": aligned, **metadata}
        self.assertFalse(structured_packet_spans(record)["scoreable"])


class ManifestTests(unittest.TestCase):
    def test_manifest_hashes_model_inputs_and_ignores_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps({"model_type": "fake"}))
            (root / "model.safetensors").write_bytes(b"weights")
            cache = root / ".cache"
            cache.mkdir()
            (cache / "secret.json").write_text("ignored")
            manifest = model_artifact_manifest(root)
            self.assertTrue(manifest["weight_hashes_complete"])
            self.assertIn("model.safetensors", manifest["files"])
            self.assertNotIn(".cache/secret.json", manifest["files"])
            expected = manifest["weights_sha256"]
            (root / "model.safetensors").write_bytes(b"changed")
            self.assertNotEqual(model_artifact_manifest(root)["weights_sha256"], expected)


if __name__ == "__main__":
    unittest.main()
