# Sealed counterfactual engineering smoke

This engineering-smoke path measures one fixed pre-action evidence check from
an identical live agent prefix. It is an external-validity check for the main
LCPL mechanism benchmark, not a replacement for it and not formal FIT/DEV/TEST
evidence.

## Integrity boundary

1. `episode_runner.py` runs a public-issue `PolicyAgent` episode and seals an
   eligible pre-action checkpoint before the proposed command executes.
2. A checkpoint contains an exact workspace clone, the prefix transcript, the
   full original proposal artifact hash, a replay fingerprint that includes
   native-logit statistics, model/RNG metadata, remaining budgets, and a
   phase-keyed seed schedule.
3. `counterfactual_runner.py` verifies the checkpoint and an actor-safe opaque
   evaluator handle, clones the prefix into independent `no_check` and `check`
   workspaces, replays the same proposal, and resumes both branches.
4. The no-check and check branches share ordinary continuation seeds.
   Verification and reconsideration have separate seed streams, so additional
   treatment calls cannot shift later ordinary decisions.
5. Private evaluator commands, patches, labels, and qualification records are
   never passed to the model-side executor. Protected evaluation begins only
   after inference ends. Full evaluator records and exception detail remain
   under each branch's evaluator-only `protected_evaluation/` directory;
   actor-safe branch artifacts retain only sealed hashes, resource counts, and
   scores. The actor process has already ended before this directory exists.
6. Only the reviewed, successfully qualified Django and SymPy engineering
   receipts hard-coded in `PROTECTED_ENGINEERING_SMOKE` can be used. Adding a
   file to the handle directory cannot expand the protected cohort.
7. The pair ID binds the complete prefix/configuration plus hashes of the
   branch runner, concrete executor, episode runner, live harness, MLX adapter,
   sandbox, and protected evaluator implementations.

An actor terminal such as `RepeatedFormatError`, `LimitsExceeded`, or
`TimeExceeded` is recorded separately from infrastructure and integrity
failure. A protected evaluator may still score an evaluable failed candidate;
the branch result does not relabel that actor failure as a successful episode.

## Reusable commands

The following command produced the fresh Gemma-1B adapter receipt used by the
audit. It requires direct Metal access on macOS.

```bash
agentic_grounding_plan/pilot/.venv/bin/python -m agentic_grounding_plan.live_agentic_v1.mlx_adapter \
  --model-path "/Users/nirajkumar/agent hallucination/agentic_grounding_plan/live_agentic_v1/models/gemma3-1b-it-4bit" \
  --model-id mlx-community/gemma-3-1b-it-4bit \
  --revision 2d44e83dc9e80843d22fb941d3d699a0b1351aa6 \
  --quantization '{"bits":4,"group_size":64}' \
  --output "/Users/nirajkumar/agent hallucination/agentic_grounding_plan/live_agentic_v1/preflights/gemma3-1b-counterfactual-v1.json" \
  --skip-weight-hashes
```

The bounded live Django smoke was launched with:

```bash
agentic_grounding_plan/pilot/.venv/bin/python -m agentic_grounding_plan.live_agentic_v1.episode_runner \
  --model gemma3-1b --task-id django__django-16408 --arm P0 \
  --output-root "/Users/nirajkumar/agent hallucination/agentic_grounding_plan/live_agentic_v1/runs/counterfactual_smoke_v1/actor_gemma3_1b_django16408_4434c794" \
  --checkpoint-root "/Users/nirajkumar/agent hallucination/agentic_grounding_plan/live_agentic_v1/checkpoints/counterfactual_smoke_v1/django16408_gemma3_1b_4434c794" \
  --model-preflight "/Users/nirajkumar/agent hallucination/agentic_grounding_plan/live_agentic_v1/preflights/gemma3-1b-counterfactual-v1.json" \
  --seed 17 --temperature 0 --step-limit 12 --max-tokens 1024 \
  --context-tokens 8192 --wall-seconds 600 --command-timeout 30 \
  --max-output-chars 12000 --max-interventions 1
```

Once a P0 run has produced a sealed eligible checkpoint, the paired runner is:

```bash
agentic_grounding_plan/pilot/.venv/bin/python -m agentic_grounding_plan.live_agentic_v1.counterfactual_runner \
  --checkpoint /absolute/path/to/decision-NNN-CHECKPOINT \
  --output-root /absolute/path/to/new-pair-root \
  --model-preflight "/Users/nirajkumar/agent hallucination/agentic_grounding_plan/live_agentic_v1/preflights/gemma3-1b-counterfactual-v1.json"
```

Never point the runner at an old checkpoint after code, protocol, model, or
preflight hashes change. Runs and pair directories are immutable and refuse
overwrite; use a fresh output root.

## 2026-11-22 audit outcome

- Adapter preflight: passed. Receipt file SHA-256:
  `c787d0cf607f8ae5632f8e7368d668c6fb349c0bf009f641f0a8e43b315c911d`.
- Adapter source SHA-256:
  `4434c794a64d8303031e099db1a8e5bc32a4a38f6ea322c1ccd7b2b77993c92f`.
- Live task: `django__django-16408`, Gemma-3 1B, P0, seed 17.
- Run ID:
  `f37ee088a7136374ab50e678425f7a839fe3b6d90c138256f4946cada4135569`.
- Result artifact SHA-256:
  `12b62ba7c126384df2df529a2d542bca3461c7724decb364a48c112f2bf61eed`.
- Honest outcome: `format_error` / `RepeatedFormatError` after three model
  calls, with zero tool calls, zero eligible decisions, zero checkpoints, no
  source changes, and intact run/checkpoint integrity.

Therefore no protected real-model pair was fabricated from this run. Gemma-1B
failed the structured-action qualification gate before an eligible pre-action
prefix existed. The functional paired path is covered by deterministic
model/environment integration tests; a real protected pair requires a model
that first produces a valid eligible packet under the frozen live protocol.

## Verification

From the workspace root, run all top-level live-agent tests explicitly so
pytest does not recurse into cloned benchmark repositories:

```bash
agentic_grounding_plan/pilot/.venv/bin/python -m pytest -q \
  agentic_grounding_plan/live_agentic_v1/test_branch_runner.py \
  agentic_grounding_plan/live_agentic_v1/test_counterfactual_runner.py \
  agentic_grounding_plan/live_agentic_v1/test_decision_menu_harness.py \
  agentic_grounding_plan/live_agentic_v1/test_episode_runner.py \
  agentic_grounding_plan/live_agentic_v1/test_fetch_v2_sources.py \
  agentic_grounding_plan/live_agentic_v1/test_lcpl_formal.py \
  agentic_grounding_plan/live_agentic_v1/test_live_harness.py \
  agentic_grounding_plan/live_agentic_v1/test_mlx_adapter.py \
  agentic_grounding_plan/live_agentic_v1/test_protected_evaluation.py \
  agentic_grounding_plan/live_agentic_v1/test_qualify_protected_tasks.py \
  agentic_grounding_plan/live_agentic_v1/test_statistical_design.py \
  agentic_grounding_plan/live_agentic_v1/test_task_manifest.py \
  agentic_grounding_plan/live_agentic_v1/test_task_manifest_v2.py \
  agentic_grounding_plan/live_agentic_v1/test_uncertainty.py
```

Current result: **144 passed, 25 subtests passed**.
