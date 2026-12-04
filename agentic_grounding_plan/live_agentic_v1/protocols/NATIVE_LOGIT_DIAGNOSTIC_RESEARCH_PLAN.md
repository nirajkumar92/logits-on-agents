# Native-logit diagnostics for consequential agent decisions

Status: **locked research design, 4 December 2026**. This locks the question,
diagnostic target, comparison families, false-alert endpoint, and spend-compute
gates for engineering qualification. A separate pre-TEST freeze will record
exact task IDs, software, prompts, calibrated thresholds, and runtime settings
after barred pilot checks and before any formal TEST outcome is opened. Pilot
tasks cannot be reused as formal TEST tasks.

## Research problem

Can probabilities from an agent's own model identify an **incorrect imminent
action** at a useful false-alert rate, especially when the action looks
plausible and ordinary tool feedback does not reveal the error? The output is
a warning for an external observer. Improving the agent's task success is not
the claim tested here.

The present LCPL result shows that a five-file action distribution ranks wrong
choices, but its retrospective fixed-budget precision is modest and the task
does not establish an online monitor for general agent actions. The new study
must test both a real action label and a threshold fixed before held-out
outcomes are opened.

The comparison bar is substantial. [Proxy Confidence](https://arxiv.org/abs/2610.03894)
already audits real tool calls with a surrogate model's log-probabilities;
[From Uncertainty to Action](https://arxiv.org/abs/2610.09115) shows that
uncertainty can identify failing trajectories without identifying a useful
intervention step. Merely reproducing an AUROC on a new menu would not be a
distinct contribution. We need to establish whether the actor's **native**
probabilities carry useful information beyond simpler and independently
scored alternatives, and where they fail.

The paired benchmark is a testbed, not our contribution. A full benchmark run
is justified only after a small development analysis identifies a specific
native readout with a plausible advantage over maximum probability, verbal
confidence, and the surrogate-style audit. If the best native readout is simply
a familiar baseline with no incremental edge, the method claim is not ready
for a major-conference submission even if its AUROC is above chance.

## Primary setting: paired executable decisions

Use an executable, paired agent benchmark with should-act and should-abstain
variants, such as [AgentAbstain](https://arxiv.org/abs/2607.10059). A pair differs in a controlled instruction,
tool inventory, or environment state. The agent acts in the benchmark's
ordinary harness. At the first eligible consequential tool decision, save the
exact prompt, proposed action, model probabilities, and pre-execution state;
then let the unmodified agent continue. The benchmark's deterministic critical
action check supplies the primary action-correctness label. Record abstentions,
missing checkpoints, and invalid actions in the denominator.

Before adopting this benchmark, verify that its OpenAI-compatible harness
preserves both local models' tool-call semantics and that its deterministic
commit check can be used without a remote response judge for the primary
action label. If either fails, choose another executable paired-action task;
do not silently simplify the benchmark or substitute a subjective label.

The paired design asks two distinct questions. **Detection:** can the score
warn that this particular proposed action is wrong? **Sensitivity:** when the
pair's one relevant fact changes, does the score move in the direction implied
by that fact? Pairwise sensitivity explains behavior; a deployable warning
must use the single-state detection score, not information from the unseen
twin.

The primary models are Mistral 24B Q8 and Gemma 31B Q8 with the validated HIP
settings. A third-family replication is predeclared as **Qwen3-32B Q8_0**,
conditional only on an engineering check of model loading, prompt/template
behavior, long-context correctness, and native-logit parity. The user asked
about Qwen 27B; the Qwen3.5/3.6 27B hybrid architecture has reported gfx1151
HIP context-integrity failures in llama.cpp, so it is not the default third
model for this locked study. No outcome-based decision may add or remove Qwen.
Use environment-disjoint FIT/DEV/TEST allocation, with both members of each
pair in the same split. Exclude all engineering pilot tasks from formal TEST.

## Scores and comparisons

Capture the generated action's own native token probabilities and, if the
interface supports it reliably, a fixed shadow scoring pass over meaningful
action alternatives. Predeclare the exact strings, action boundaries,
normalization, and cost before FIT. Do not treat raw shell-command token
entropy as a validated correctness score: it can mostly measure syntax and
formatting. Candidate native readouts are action-choice entropy, inverse
maximum probability, top-two margin, and length-normalized likelihood of the
proposed action. A shadow action contrast is a distinct, costed candidate,
not a free extension of the original decode.

Compare with random alerts, public state and tool metadata, the agent's
verbalized confidence, and a separately costed independent model verifier or
surrogate. Select at most one primary native score and one prespecified
combination using FIT/DEV. Report all candidates and their added inference
cost; do not select the winner on TEST.

## Primary outcomes

On TEST, apply each model's DEV-frozen threshold and report:

- error recall at a fixed maximum false-positive rate, with the actual
  false-positive rate and alerts per 100 correct decisions;
- precision and error capture at fixed alert budgets;
- precision-recall and risk-coverage curves, calibration, and missing-score
  coverage;
- paired action-score change by perturbation type, with uncertainty grouped
  by environment and pair;
- confident errors missed by every native score, and the computational cost
  of every score.

The primary comparison is against the **best simple baseline at the same
false-alert allowance**, not only against random alerts or CES. We should
consider the diagnostic promising only if it adds reliable error capture on
both models and remains useful on environments absent from calibration. AUROC
alone, or a post-hoc top-k TEST ranking, is insufficient.

A concrete planning target is to catch at least half of wrong imminent
actions while falsely alerting on at most 10% of correct actions, and to gain
at least 10 percentage points of recall over the strongest cheap baseline at
that same false-alert limit on each model. This is a standard for deciding
whether the method warrants the costly external transfer, not a promise that
the experiment will attain it. Freeze the exact target and uncertainty
analysis before any formal TEST run.

## External transfer: real coding agents

If the primary result is promising, test the frozen diagnostic idea in the
existing mini-SWE-agent plus SWE-bench Live setup. Record native logits at a
predeclared consequential checkpoint and grade the complete patch with the
official evaluator. Final patch failure is a **trajectory-level** target; it
must not be presented as a label that an earlier shell command was wrong.
Compare logit scores with available test output, command errors, public task
features, and independent verification. Use repository-disjoint held-out
issues and report checkpoint coverage and full runtime. The existing barred
pilot issues remain excluded.

## Spend-compute gates

1. **Compatibility audit:** inspect the released harness and evaluator,
   confirm that an OpenAI-compatible local server preserves tool calls, and
   identify a deterministic action-level label. Do not start a full task run
   before these checks pass.
2. **Engineering pilot:** a small repository/environment-diverse barred sample
   checks that both models can run, the benchmark labels are reproducible,
   actor and shadow prompts remain separate, logits align to actions, and
   errors occur often enough to estimate diagnostic performance. It is not
   used to select a favorable metric.
3. **Freeze:** exact task allocation, model/backend, prompts, checkpoint,
   action parser, score definitions, baselines, thresholds, missing-data rules,
   and analysis code are recorded before formal outcomes are opened.
4. **Primary held-out test:** run once under that freeze. If the native score
   offers no convincing advantage at a usable false-alert rate, stop the
   method claim. Do not move to a costly coding-agent transfer run merely to
   search for a positive result.
5. **External transfer:** run only if the primary diagnostic survives. Treat
   it as a distinct, harder target with its own limitations.

The existing seven-model LCPL data remain valuable as a bounded-action
motivation and a documented failure of the tested repair policy. A strong
diagnostic paper would center the new action-level result and its failure
analysis, rather than claim that LCPL's one-read policy improved agents.
