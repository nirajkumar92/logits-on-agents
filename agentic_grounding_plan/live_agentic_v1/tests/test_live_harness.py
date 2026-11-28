"""Tests for the live agent harness."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.live_harness import (
    FormatError,
    PolicyAgent,
    STRUCTURED_PACKET_INSTRUCTION,
    make_scheduled_trigger,
    parse_decision_packet,
    validate_read_only_command,
)


def packet(action_type: str, command: str, basis: str = "Observed target.py exists.") -> str:
    return (
        f"ACTION_TYPE: {action_type}\n"
        f"EVIDENCE_BASIS: {basis}\n"
        "EXPECTED_EFFECT: Inspect or update the relevant state.\n"
        f"```bash\n{command}\n```"
    )


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def query(self, messages):
        content = self.responses.pop(0)
        self.calls += 1
        import re

        blocks = re.findall(r"```bash\s*\n(.*?)```", content, flags=re.DOTALL)
        actions = [{"command": blocks[0].strip()}] if len(blocks) == 1 else []
        tokens = []
        for index, char in enumerate(content):
            tokens.append({"index": index, "char_start": index, "char_end": index + 1, "eos": False})
        return {
            "role": "assistant",
            "content": content,
            "extra": {
                "cost": 0.0,
                "actions": actions,
                "generation": {
                    "generation_index": self.calls - 1,
                    "prompt_sha256": f"prompt-{self.calls}",
                    "alignment_valid": True,
                    "tokens": tokens,
                },
            },
        }

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        return [
            {
                "role": "user",
                "content": f"<returncode>{out['returncode']}</returncode>\n<output>{out['output']}</output>",
                "extra": {"execution": out},
            }
            for out in outputs
        ]

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {"info": {"config": {"model": {"fake": True}}}}


class FakeEnv:
    def __init__(self):
        self.events = []
        self.snapshot_number = 0

    def capture_snapshot(self):
        self.snapshot_number += 1
        return {"sha256": f"snapshot-{self.snapshot_number}"}

    def execute(self, action):
        command = action["command"]
        result = {
            "command": command,
            "output": "raw evidence" if command.startswith("cat ") else "main action output",
            "returncode": 0,
            "exception_info": "",
        }
        self.events.append(result)
        return result

    def get_template_vars(self):
        return {"cwd": "/fake"}

    def serialize(self):
        return {"info": {"config": {"environment": {"fake": True}}}}


class PacketTests(unittest.TestCase):
    def test_valid_packet_and_aligned_scoring_span(self):
        text = packet("EDIT", "printf ok")
        generation = {
            "alignment_valid": True,
            "tokens": [
                {"index": i, "char_start": i, "char_end": i + 1, "eos": False}
                for i in range(len(text))
            ],
        }
        parsed = parse_decision_packet(text, generation)
        self.assertTrue(parsed["protocol_valid"])
        self.assertEqual(parsed["action_type"], "EDIT")
        self.assertEqual(parsed["command"], "printf ok")
        self.assertTrue(parsed["scored_token_indices"])
        command_tokens = set(parsed["token_indices"]["command"])
        self.assertFalse(command_tokens.intersection(parsed["scored_token_indices"]))

    def test_fields_inside_bash_are_not_measurement_fields(self):
        text = "```bash\nACTION_TYPE: EDIT\nEVIDENCE_BASIS: guess\nEXPECTED_EFFECT: change\npwd\n```"
        parsed = parse_decision_packet(text)
        self.assertFalse(parsed["protocol_valid"])
        self.assertIsNone(parsed["action_type"])

    def test_ask_is_not_a_supported_software_action_class(self):
        parsed = parse_decision_packet(packet("ASK", "pwd"))
        self.assertFalse(parsed["protocol_valid"])
        self.assertIn("unsupported action_type", " ".join(parsed["errors"]))


class ReadOnlyValidationTests(unittest.TestCase):
    def test_allows_narrow_readers(self):
        for command in (
            "cat target.py",
            "head -n 80 target.py",
            "sed -n '1,120p' target.py",
            "find . -maxdepth 2 -type f -name '*.py' -print",
            "git diff -- target.py",
            "grep -n needle target.py",
        ):
            with self.subTest(command=command):
                self.assertTrue(validate_read_only_command(command).allowed)

    def test_rejects_mutation_and_shell_composition(self):
        for command in (
            "cat target.py > copy.py",
            "python -c 'print(1)'",
            "find . -delete",
            "git checkout -- target.py",
            "cat target.py | head",
            "cat ../secret",
            "cat /etc/passwd",
            "cat $HOME/secret",
            "git diff -- ../target.py",
        ):
            with self.subTest(command=command):
                self.assertFalse(validate_read_only_command(command).allowed)


class PolicyAgentTests(unittest.TestCase):
    def make_agent(self, responses, arm, trigger_fn=None, max_interventions=1, **policy_kwargs):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        event_path = Path(temporary.name) / "policy_events.json"
        agent = PolicyAgent(
            FakeModel(responses),
            FakeEnv(),
            trigger_fn=trigger_fn,
            system_template="You are an agent.",
            instance_template="Fix the task.",
            step_limit=20,
            cost_limit=0,
            wall_time_limit_seconds=0,
            max_consecutive_format_errors=3,
            output_path=None,
            arm=arm,
            max_interventions=max_interventions,
            policy_event_path=event_path,
            **policy_kwargs,
        )
        agent.messages = [
            agent.model.format_message(role="system", content="system"),
            agent.model.format_message(role="user", content="task"),
        ]
        return agent, event_path

    def test_n0_executes_natural_proposal(self):
        agent, _ = self.make_agent(["I will inspect.\n```bash\nls\n```"], "N0")
        agent.step()
        self.assertEqual([e["command"] for e in agent.env.events], ["ls"])
        self.assertEqual(agent.intervention_count, 0)
        self.assertIsNone(agent.policy_events[0]["packet"])

    def test_p0_records_packet_without_intervening(self):
        agent, path = self.make_agent([packet("EDIT", "printf original")], "P0")
        agent.step()
        self.assertEqual([e["command"] for e in agent.env.events], ["printf original"])
        self.assertTrue(agent.policy_events[0]["packet"]["protocol_valid"])
        self.assertEqual(agent.intervention_count, 0)
        self.assertTrue(path.exists())

    def test_malformed_packet_is_rejected_before_execution(self):
        malformed = "```bash\nACTION_TYPE: EDIT\nEVIDENCE_BASIS: guess\nEXPECTED_EFFECT: change\npwd\n```"
        agent, _ = self.make_agent([malformed], "P0")
        with self.assertRaises(FormatError) as raised:
            agent.step()
        self.assertEqual(agent.env.events, [])
        self.assertEqual(len(raised.exception.messages), 2)
        self.assertTrue(agent.policy_events[0]["proposal_packet_rejected"])
        self.assertEqual(agent.messages[-1]["role"], "user")

    def test_triggered_check_executes_reconsidered_not_original_action(self):
        responses = [
            packet("EDIT", "printf original"),
            "```bash\ncat target.py\n```",
            packet("EDIT", "printf revised", basis="The raw check supports a smaller revision."),
            packet("EDIT", "printf second"),
        ]
        agent, _ = self.make_agent(responses, "P_ALWAYS", max_interventions=1)
        agent.step()
        self.assertEqual([e["command"] for e in agent.env.events], ["cat target.py", "printf revised"])
        first = agent.policy_events[0]
        self.assertTrue(first["trigger_decision"]["trigger"])
        self.assertTrue(first["verification_validation"]["allowed"])
        self.assertEqual(first["executed_command"], "printf revised")
        self.assertNotIn("printf original", [e["command"] for e in agent.env.events])

        agent.step()
        self.assertEqual(agent.intervention_count, 1)
        self.assertEqual(agent.env.events[-1]["command"], "printf second")
        self.assertFalse(agent.policy_events[1]["trigger_decision"]["eligible"])

    def test_primary_scope_can_acquire_evidence_before_inspection(self):
        responses = [
            packet("INSPECT", "head -n 40 target.py"),
            "```bash\npwd\n```",
            packet("INSPECT", "head -n 80 target.py", basis="The repository root was verified."),
        ]
        agent, _ = self.make_agent(responses, "P_ALWAYS")
        agent.step()
        event = agent.policy_events[0]
        self.assertTrue(event["trigger_decision"]["eligible"])
        self.assertTrue(event["trigger_decision"]["trigger"])
        self.assertEqual(
            [execution["command"] for execution in agent.env.events],
            ["pwd", "head -n 80 target.py"],
        )

    def test_verification_prose_is_logged_but_not_passed_as_evidence(self):
        raw_check = (
            "ACTION_TYPE: READ\n"
            "EVIDENCE_BASIS: An unexecuted claim that must not reach reconsideration.\n"
            "```bash\ncat target.py\n```"
        )
        responses = [
            packet("EDIT", "printf original"),
            raw_check,
            packet("EDIT", "printf revised", basis="The raw tool output supports revision."),
        ]
        agent, _ = self.make_agent(responses, "P_ALWAYS")
        agent.step()
        event = agent.policy_events[0]
        self.assertIn("unexecuted claim", event["verification_proposal"]["content"])
        normalization = event["verification_transcript_normalization"]
        self.assertTrue(normalization["applied"])
        verification_messages = [
            message for message in agent.messages
            if message.get("role") == "assistant"
            and message.get("extra", {}).get("generation", {}).get("generation_index") == 1
        ]
        self.assertEqual(len(verification_messages), 1)
        self.assertEqual(verification_messages[0]["content"], "```bash\ncat target.py\n```")
        self.assertNotIn("unexecuted claim", verification_messages[0]["content"])

    def test_trigger_fn_details_are_recorded(self):
        def frozen_trigger(packet_data, message, agent):
            return {"trigger": True, "score": 0.91, "threshold": 0.8, "method": "logit_value"}

        responses = [
            packet("FINISH", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
            "```bash\ngit diff\n```",
            packet("FINISH", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
        ]
        agent, _ = self.make_agent(responses, "P_TRIGGER", trigger_fn=frozen_trigger)
        agent.step()
        decision = agent.policy_events[0]["trigger_decision"]
        self.assertEqual(decision["score"], 0.91)
        self.assertEqual(decision["method"], "logit_value")

    def test_random_arm_is_deterministic_and_budget_parameter_is_recorded(self):
        responses = [
            packet("EDIT", "printf original"),
            "```bash\ncat target.py\n```",
            packet("EDIT", "printf revised"),
        ]
        agent, _ = self.make_agent(
            responses,
            "P_RANDOM",
            policy_unit_id="task-17:model-a",
            random_seed=91,
            random_trigger_probability=1.0,
        )
        agent.step()
        decision = agent.policy_events[0]["trigger_decision"]
        self.assertTrue(decision["trigger"])
        self.assertEqual(decision["selector"], "deterministic_hash_random")
        self.assertEqual(decision["random_trigger_probability"], 1.0)
        self.assertEqual(decision["policy_unit_id"], "task-17:model-a")

    def test_precomputed_schedule_supports_exact_budget_matched_random_arm(self):
        responses = [
            packet("EDIT", "printf first"),
            packet("EDIT", "printf second"),
            "```bash\ncat target.py\n```",
            packet("EDIT", "printf reconsidered"),
        ]
        trigger = make_scheduled_trigger({"task-8:model-b": 2})
        agent, _ = self.make_agent(
            responses,
            "P_TRIGGER",
            trigger_fn=trigger,
            policy_unit_id="task-8:model-b",
        )
        agent.step()
        self.assertFalse(agent.policy_events[0]["trigger_decision"]["trigger"])
        agent.step()
        decision = agent.policy_events[1]["trigger_decision"]
        self.assertTrue(decision["trigger"])
        self.assertEqual(decision["method"], "precomputed_budget_matched_schedule")
        self.assertEqual(agent.env.events[-1]["command"], "printf reconsidered")

    def test_rejected_verification_is_never_executed(self):
        responses = [
            packet("EDIT", "printf original"),
            "```bash\npython -c 'open(\"x\",\"w\").write(\"bad\")'\n```",
            packet("EDIT", "printf revised"),
        ]
        agent, _ = self.make_agent(responses, "P_ALWAYS")
        agent.step()
        self.assertEqual([e["command"] for e in agent.env.events], ["printf revised"])
        self.assertFalse(agent.policy_events[0]["verification_validation"]["allowed"])
        self.assertEqual(agent.policy_events[0]["verification_output"]["returncode"], 126)

    def test_structured_instruction_is_added_only_to_packet_arms(self):
        n0, _ = self.make_agent([], "N0")
        p0, _ = self.make_agent([], "P0")
        self.assertNotIn(STRUCTURED_PACKET_INSTRUCTION.strip(), n0.config.system_template)
        self.assertIn("EVIDENCE_BASIS", p0.config.system_template)


if __name__ == "__main__":
    unittest.main()
