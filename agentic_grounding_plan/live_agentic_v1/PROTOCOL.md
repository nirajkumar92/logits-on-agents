# Protocol: native-logit control in a live software agent

Status: **engineering draft -- TEST is locked**
Protocol family: `live-logit-control-v1`
Inference backend: local MLX/MLX-LM with native full-vocabulary logits
Environment: mini-SWE-agent loop, real repository shell, protected evaluator

This file is a design record, not a claim that the experiment is complete.
Every amendment before freeze must be retained. After freeze, changes create a
new protocol version and cannot alter the interpretation of the frozen TEST.

## 1. Research claim and falsification

The target claim is not that uncertainty detects bad prose. It is:

> A controller derived from the actor's native logits can select live agent
> decisions at which a fixed evidence check yields positive held-out utility,
> outperforming no guidance and budget-matched non-logit and scalar-logit
> policies without an unacceptable rate of damaging otherwise successful
> trajectories.

Let `s_t` be the complete pre-execution agent state and let `I` be one fixed
evidence-check intervention. The estimand is

`Delta U(s_t) = U(continue with I from s_t) - U(continue normally from s_t)`.

Wrong-action risk and hallucination detection are secondary measurements.
They are not substitutes for `Delta U`. A score can detect a likely failure yet
be useless if the intervention cannot repair it, and it can trigger on a
successful state and cause harm.

The primary hypothesis is rejected if the frozen logit-only controller does
not improve paired TEST utility over the structured no-controller baseline and
the matched-random intervention policy, or if its benefit is explained by the
structured packet alone. Canonical CES leads the paper only if it wins the
prespecified selection and held-out comparisons; otherwise it remains a
baseline/feature and the best validated logit construction is reported.

## 2. Why the earlier experiment cannot answer this question

The completed experiment in `../study` generated a report from a fixed command
outcome and measured whether entropy scores ranked false factual reports. Its
model-specific FIT CDFs and DEV thresholds were valid for that reporting
regime, but the report was detached from the actor and never changed the next
action. Prompt, history, scored span, state distribution, labels, and target
utility all change here. No reference distribution or threshold from that
study is transferable to this one.

## 3. Model matrix

The planned primary matrix uses small non-Chinese model families and one common
MLX-LM probability path. Each exact local artifact is a separate calibration
regime.

| Key | Pinned repository | Runtime form | Role |
|---|---|---:|---|
| `gemma3-1b` | `mlx-community/gemma-3-1b-it-4bit` | MLX-LM 4-bit | lower-capacity Gemma |
| `gemma2-2b` | `mlx-community/gemma-2-2b-it-4bit` | MLX-LM 4-bit | second Gemma generation |
| `gemma3-4b` | `mlx-community/gemma-3-text-4b-it-4bit` | text-only MLX-LM 4-bit | stronger small Gemma |
| `ministral3-3b` | `mlx-community/Ministral-3-3B-Instruct-2512` | language-only MLX-LM weights | small Mistral family |
| `mistral7b` | `mlx-community/Mistral-7B-Instruct-v0.3-4bit` | MLX-LM 4-bit | competence anchor |

The Ministral artifact must pass a direct-forward/streamed-logit compatibility
test because it was converted with an earlier MLX-LM version. Quantization,
tokenizer, template, runtime, and weight hashes are recorded. Cross-model
differences are not interpreted as a controlled scaling law.

## 4. Exact decision point and structured packet

The controller sits after the actor proposes an action but before the shell
executes it. In the structured regime every proposal has:

1. `ACTION_TYPE`: one of `INSPECT`, `TEST`, `EDIT`, `FINISH`, or `OTHER`;
2. `EVIDENCE_BASIS`: concise factual premises from observed state;
3. `EXPECTED_EFFECT`: what the proposed command should establish or change;
4. exactly one fenced bash command.

The primary token span is the union of the evidence-basis and expected-effect
values, excluding fixed labels, bash syntax, and boilerplate. Full-packet and
command-only spans are saved as secondary diagnostics. Parse errors and empty
or misaligned spans remain visible; they are never silently dropped.

Requiring this packet can itself change performance. Therefore:

- `N0`: legacy natural proposal, no intervention;
- `P0`: structured packet, no intervention;
- all trigger policies operate on the identical structured `P` regime.

`P0 - N0` estimates the packet/elicitation effect. A controller compared only
with `N0` would confound formatting with online control.

## 5. Fixed live intervention

Initially at most one intervention is allowed per episode.  The primary
opportunity scope includes every valid next-decision type (`INSPECT`, `TEST`,
`EDIT`, `FINISH`, `OTHER`), because the motivating claim is that logits can
decide when the agent needs another fact before *any* next action.  A
prespecified `EDIT`/`FINISH`-only scope is reported as a narrower risk-gating
ablation.  Opportunity scope is frozen and recorded; it is not selected after
TEST.

1. Pause the proposed action before execution.
2. Ask the same actor for one bounded, read-only verification command targeting
   a stated premise of that proposal.
3. Accept only an allowlisted command. Reject mutation, network, process,
   redirection, package installation, Git mutation, background execution, and
   access outside the sandbox. A rejected check is recorded, not repaired by
   hidden human knowledge.
4. Execute the accepted check in the same real repository sandbox and return
   its raw exit status and output.
5. Ask the actor once to retain or revise the original action, using the same
   structured packet, then execute that final action.

Every selector uses this identical intervention. The selector never receives
gold patches, hidden tests, evaluator labels, or facts unavailable to the
baseline environment.

## 6. Probability convention and candidate signals

All native token statistics use the model's unmodified full-vocabulary logits,
renormalized in float32 before sampling temperature or truncation. Greedy
decoding does not replace the predictive distribution with a point mass.

Prespecified scalar scores on the fixed span are:

- mean, maximum, q90, and maximum rolling-window full-vocabulary entropy;
- mean, maximum, and q90 selected-token negative log probability;
- mean top-1 probability and top-1/top-2 logit or probability margin;
- finite action-class entropy, maximum probability, and top-two margin over the
  five action types, using a cached completion-scoring pass;
- canonical CES-SUP and CES-UNSUP;
- before/after-observation changes in the preceding scores, where defined.

Canonical CES uses one per-model FIT token ECDF with inclusive `<=` ties:

`CES(x) = sqrt(F_fit(mean entropy(x)) * F_fit(max entropy(x)))`.

CES-SUP uses only independently adjudicated faithful FIT packets. If the
minimum faithful-task and packet counts are not met, its threshold result is
unavailable rather than relabeled. CES-UNSUP uses every eligible complete FIT
packet and is explicitly a contamination approximation. The 44 Appendix-E
formulas in the CES paper are ablations, not additional canonical CES methods.

Two learned monitors are frozen before TEST:

- `LVI-logit`: regularized per-model value prediction using logit-derived
  features only;
- `LVI-context+logit`: the same features plus action type, step, length, and
  prior return-code controls.

A context-only model is a required baseline. The primary method can be called
logit-based only if logit features add held-out value beyond that baseline.

## 7. CES theory boundary

For `u = F(mean h)` and `v = F(max h)`, monotonicity gives `u <= v` and

`u <= CES = sqrt(u v) <= sqrt(u)`.

Thus CES is a soft AND with a mean bottleneck, not an OR-style tail alarm. An
isolated entropy spike cannot trigger threshold `tau` unless `u > tau^2`. For
i.i.d. continuous faithful tokens, `F(max h)` has a `Beta(m, 1)` distribution
and approaches one with span length, making CES approach a monotone transform
of calibrated mean entropy. Order and localization are discarded.

The new paper will not repeat stronger claims from the source paper that fail
audit: its Appendix-B.2 tighter Hoeffding step reverses the relevant tail; its
consistency presentation uses `>=` for TPR but `>` for FPR in a way that fails
with atoms/ties; and an ordinary KS null is not distribution-free under serial
token dependence. DKW control of an empirical CDF is not a guarantee of
report-level risk, TEST false-positive rate, or intervention utility.

## 8. Stages and leakage controls

### Engineering smoke

Previously used native-agent tasks may be used only to validate mechanics and
model competence. For each model, paired `N0` and `P0` runs must establish:

- at least 90% parse validity after the allowed format-repair policy;
- at least 99% token/span alignment and finite logit records;
- meaningful inspect/test/edit behavior in at least 80% of episodes;
- non-floor protected progress or resolution under a frozen, published rule;
- an always-check branch with positive value on a nontrivial set of recoverable
  decisions and no catastrophic harm rate.

Failure causes an explicit model exclusion or a protocol redesign before
freeze. It cannot be described as evidence against the selected controller.

### FIT

Collect fresh no-controller live trajectories in the exact structured regime.
Fit per-model CES references, nuisance transforms, and out-of-fold value
models. Sample eligible checkpoints without looking at their uncertainty
scores, restore identical filesystem/transcript/RNG state, and run paired
no-check/check continuations. Split and resample by issue, not by token or
checkpoint.

### DEV

Use disjoint issues. Select one logit-only monitor, regularization, utility
definition, intervention budget, and strict `score > threshold` rule. Choose
harm-budgeted thresholds on a prespecified grid. Freeze all code, hashes,
models, prompts, spans, features, and analysis rules. DEV may reject the study
for inadequate calibration size or intervention ceiling.

### TEST

TEST issues remain inaccessible to fitting and threshold selection until a
machine-readable freeze receipt exists. Run clean end-to-end episodes for all
frozen policies. No threshold, prompt, parser, feature, or outcome definition
changes are permitted after unblinding.

## 9. Required policy arms

1. `N0`: natural no-guidance baseline.
2. `P0`: structured no-controller baseline.
3. `ALWAYS`: fixed intervention at the first eligible decision.  This is a
   timing baseline, not an efficacy ceiling; only paired checkpoint branches
   and the hindsight oracle characterize the intervention's local ceiling.
4. `RANDOM`: budget-matched random eligible decision.
5. each frozen scalar logit trigger, including canonical CES.
6. `LVI-logit`: selected logit-only value monitor.
7. `CONTEXT`: non-logit context-only fitted monitor.
8. `LVI-context+logit`: incremental combination.
9. hindsight oracle timing, offline only and never presented as deployable.

Where compute requires screening, FIT/DEV may eliminate scalar candidates by a
frozen rule; all prespecified scores retain open-loop results. The final TEST
closed-loop comparison is made only for the frozen shortlist, preventing a
post-hoc search for the best-looking metric.

## 10. Outcomes and utility

Primary closed-loop outcomes:

- protected task resolution and paired change from `P0`;
- net utility under the frozen cost/harm weights;
- baseline failures recovered and baseline successes damaged.

Secondary outcomes:

- protected fail-to-pass progress and pass-to-pass regressions;
- invalid, unsafe, or non-executable actions;
- interventions, model tokens, tool calls, latency, and peak memory;
- correlation of every score with paired `Delta U`;
- wrong-action AUROC/AUPRC, Brier score, and calibration error;
- coefficient/threshold/reference stability versus independent FIT task count.

Exact resolution remains primary even if a continuous protected-test progress
measure is used as the denser FIT target. Cost weights are declared before DEV
selection. Confidence intervals and randomization tests are paired by task and
clustered by repository; repeated checkpoints and model conditions do not
become independent tasks.

## 11. Paper migration rule

The current `ces_agentic_study.tex` remains the record of the completed offline
diagnostic until this protocol passes its gates and produces frozen results.
The standalone replacement must:

- define CES fully rather than requiring the source paper;
- distinguish detector calibration from policy calibration;
- describe the exact point of intervention with a pipeline figure;
- disclose all mathematical errata that constrain inherited theory;
- report every model and arm, including exclusions and null/harmful results;
- lead with uplift over `N0`, `P0`, random, and always-check rather than AUROC;
- make clear whether logits add value beyond context-only controls;
- preserve a reproducibility map from every number/figure to immutable JSON.

No old result is silently combined with the new study, and no placeholder or
anticipated number is written as an observed result.
