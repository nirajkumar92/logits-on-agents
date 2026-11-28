# CES-FAITHFUL calibration

CES-FAITHFUL is the source-style supervised CES reference. It pools token
entropies only from FIT notes that a hallucination oracle labels factually
faithful. It is not the same as CES-ACTION, whose members are selected because
the file-localization action was correct.

The workflow has four immutable stages:

1. `build_packets` extracts the public issue, five candidate paths, and initial
   note from all 90 FIT actors. It writes a public blinded packet and a separate
   actor-binding key. No evaluator output, correct path, branch outcome, entropy,
   or CES score is exposed to the judge.
2. `build_path_oracle` resolves the path asserted inside the note using only the
   five public candidates, then compares that resolved path with the frozen FIT
   canonical path in a protected artifact. The canonical path is never shown to
   the rationale judge.
3. `judge` masks the proposed candidate path and applies a fixed,
   temperature-zero hallucination-oracle prompt to the remaining rationale. The
   local script is resumable through `judgments.partial.jsonl`; with
   `--path-oracle`, it skips notes that already failed the protected path check.
4. `compile_labels` requires both components to pass, binds completed judgments
   back to actor hashes, and writes
   the exact sealed schema accepted by `calibration.pipeline --faithfulness-labels`.
   Disagreement or `unclear` cannot silently enter the reference: a separate
   blinded adjudication artifact is required.
5. Re-run calibration and DEV selection into a new output directory. Actor and
   evaluator inference are reused; they must not be regenerated.

For the strongest paper result, run two judge models and adjudicate their
disagreements. A single independent LLM judge is consistent with the oracle
interface in the CES source paper, but two-judge agreement is more defensible.

Example commands:

```bash
python -m agentic_grounding_plan.live_agentic_v1.faithfulness.build_packets \
  --catalog agentic_grounding_plan/live_agentic_v1/manifests/lcpl_fit_dev_rank_matched_catalog_v1.json \
  --actor-root agentic_grounding_plan/live_agentic_v1/runs/lcpl_rank_matched_v4_modular \
  --model gemma2-2b \
  --stratum private_gold_conditioned_strict_production_rank_type_matched_v1 \
  --output-dir agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b

python -m agentic_grounding_plan.live_agentic_v1.faithfulness.build_path_oracle \
  --packet agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/blinded_packet.json \
  --key agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/packet_key.json \
  --actor-root agentic_grounding_plan/live_agentic_v1/runs/lcpl_rank_matched_v4_modular \
  --private-root agentic_grounding_plan/live_agentic_v1/protected_evaluator/lcpl_fit_dev_rank_matched_v1 \
  --output agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/protected_path_oracle_v2.json

python -m agentic_grounding_plan.live_agentic_v1.faithfulness.judge \
  --packet agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/blinded_packet.json \
  --judge-model mistral7b \
  --model-manifest agentic_grounding_plan/live_agentic_v1/model_manifest.json \
  --model-preflight agentic_grounding_plan/live_agentic_v1/preflights/mistral7b.json \
  --path-oracle agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/protected_path_oracle_v2.json \
  --output-dir agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/judges/mistral7b

python -m agentic_grounding_plan.live_agentic_v1.faithfulness.compile_labels \
  --packet agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/blinded_packet.json \
  --key agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/packet_key.json \
  --path-oracle agentic_grounding_plan/live_agentic_v1/faithfulness_outputs/lcpl_rank_matched_v4_modular/gemma2-2b/protected_path_oracle_v2.json \
  --judgments PATH/TO/JUDGE_A/judgments.json \
  --judgments PATH/TO/JUDGE_B/judgments.json \
  --adjudication PATH/TO/ADJUDICATOR/judgments.json \
  --output PATH/TO/faithfulness_labels.json
```

Then pass the result to a fresh FIT calibration directory:

```bash
python -m agentic_grounding_plan.live_agentic_v1.calibration.pipeline fit \
  --catalog PATH/TO/catalog.json --actor-root PATH/TO/runs \
  --evaluation-root PATH/TO/evaluations --diagnostics-root PATH/TO/private_menus \
  --model gemma2-2b \
  --stratum private_gold_conditioned_strict_production_rank_type_matched_v1 \
  --faithfulness-labels PATH/TO/faithfulness_labels.json \
  --output-dir PATH/TO/new_immutable_fit_directory
```
