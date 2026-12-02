# Paper story and next external experiment

This is a local editorial and study-design review of the combined seven-model manuscript. It does not change any frozen LCPL result or authorize a new formal run.

The local manuscript revision now opens Results with the three locked-TEST
answers and keeps the policy-freeze explanation immediately before the
seven-model tables. Detailed FIT and DEV findings have moved to the appendix;
their positive component results remain visible there with their limitations.

## The defensible result now

The central result is a separation of three targets: initial decision error, benefit from a particular observation, and whether to accept a revision. On the common 64-issue locked LCPL test, note-free action entropy beats CES-U and the public-context error model on all seven served checkpoints. The equal-model AUROCs are 0.809, 0.583, and 0.626, respectively. These are descriptive means over correlated models on the same issues. The shared reading controller moves 336/448 initial correct decisions to 337/448 final correct decisions, with six recoveries and five harms; real evidence exceeds matched neutral text by two decisions. This is a diagnostic finding and a negative intervention finding under one five-file, one-read protocol.

The paper should say that native action logits can warn of a likely wrong *bounded file decision*. It should not say that entropy identifies a useful file, that the current policy reliably improves agent success, or that seven checkpoints on one issue set prove generality across agent tasks. CES is a motivated comparator, not the proposed method. The evaluation protocol, paired neutral continuation, and diagnosis-versus-control distinction are the scientific contribution.

The current shared policy is a no-refit harmonized analysis: its exact composition was frozen prospectively for HIP TEST but applied after sealing the MLX TEST records. The originally selected prospective MLX policy is separately reported and also flat. Keep that distinction prominent in the abstract, main table caption, and conclusion. The seven model rows share issues and model families, so a seven-for-seven win is not seven independent replications.

## What an ICML reviewer is likely to ask

1. **Does this transfer beyond a five-way localization decision?** The current task is controlled and valuable, but is not full autonomous repair. A distinct harness and outcome are the most important missing evidence for the diagnostic claim.
2. **Does the diagnostic change an agent outcome at matched cost?** AUROC alone is not a routing result. The selected one-read controller is almost flat and must remain so in the paper.
3. **What does action scoring cost?** The five-label rotation scorer uses multiple short passes. Any compute-allocation result must include those passes, token counts, latency, and GPU time.
4. **Could public issue difficulty explain the signal?** Keep the context-only baseline. On a new harness, compare against prompt length, step count, repository, and simple confidence or margin scores under the same prediction time.
5. **How prospective is the result?** Do not tune a new intervention on opened LCPL TEST labels or call a post-hoc route a held-out win.

ICML 2027 explicitly recognizes rigorous [Negative Results](https://icml.cc/Conferences/2027/ContributionTypes) and [Datasets, Evaluations, and Benchmarks](https://icml.cc/Conferences/2027/ContributionTypes) as contribution types. The latter fits best if the paper's primary contribution remains the staged evaluation and the measured gap between diagnosis and control. A strong negative-results paper would need to show that the failure is broad and informative, rather than one weak controller on one task. The [2027 call](https://icml.cc/Conferences/2027/CallForPapers) limits the main text to eight pages and requires an AI disclosure statement; the present compiled draft is 37 pages including appendices and needs a separate main-text compression pass before submission.

## Only two AMD models in the next experiment

Use Mistral 24B Q8 and Gemma 31B Q8. Keep mini-SWE-agent fixed as the second harness and full patch resolution as the new task. The one-issue SWE-bench Verified smoke already establishes that both models can complete the local Docker loop; it is not an effect estimate. Its 20-step cap constrained Gemma, so choose the formal cap and context behavior on barred pilot issues before collecting research outcomes.

The first scientific stage should be **diagnostic transfer**, with no intervention. At one predeclared, widely covered checkpoint in each trajectory, score a bounded high-level action menu in a shadow call without changing the agent's messages or chosen command. Also record same-pass command-token uncertainty as a distinct comparator. A five-file LCPL action entropy cannot be copied to arbitrary shell text and called the same metric. Validate label rotations, prompt alignment, no behavioral perturbation, score repeatability, and exact inference cost. The outcome is final official patch resolution, so call the target *trajectory-failure risk*, not correctness of an individual shell action. Report AUROC and average precision, error capture at fixed review budgets, and risk--coverage curves for each model. Compare with CES/token uncertainty, top-action probability, margin, public issue and trajectory features, and a cheap self-report baseline if its extra-call cost is counted. Keep tasks with no eligible checkpoint in the denominator and report coverage.

The second stage, only if the pilot shows a usable checkpoint and headroom, is **selective escalation** at that checkpoint. Fix one intervention for both models before formal evaluation: a deterministic read-only repository check and one reconsideration opportunity is the most controlled first choice. Compare the unchanged continuation, real check, and token-matched neutral check from the identical saved Docker and conversation state. A fixed-budget random trigger, context-only trigger, action-logit trigger, always-check, and no-check baselines answer whether logits allocate the check better than simpler rules. Record rescues, harms, resolution, test progress, invalid actions, tokens, latency, and GPU time. A stronger-model handoff may be studied separately, but should not be mixed with the evidence-check treatment because it changes both model capability and evidence.

Do not select only baseline failures or successful checkpoints after looking at outcomes. Use repository-aware task allocation and issue-level paired inference. Choose formal sample size from barred runtime and checkpoint-coverage pilots. At 50--100 tasks, a one- or two-decision policy difference will remain uncertain; the diagnostic ranking may be the more realistic primary outcome under a limited compute budget.

For the formal external benchmark, mini-SWE-agent on SWE-bench Verified is the lowest-engineering-cost route because the local smoke and official grader work. Its public tasks have documented [contamination and test-validity concerns](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/), so it should be described as an external stress test, not a clean measure of frontier coding skill. My preference is to use Verified only for engineering pilots, then run a temporally selected Python cohort from [SWE-bench Live](https://github.com/microsoft/SWE-bench-Live) for the formal result if a barred environment pilot confirms the exact mini-SWE-agent protocol and local grading. The newer [SWE-bench Pro V2 public split](https://labs.scale.com/leaderboard/swe_bench_pro_public_v2) is another credibility option, but its much harder tasks may give these local models too few successful repairs to evaluate a policy. If Live cannot be made reliable locally, use Verified as the explicitly limited fallback. Freeze this choice before viewing formal outcomes.

## Why not lead with 24B-to-31B routing yet?

The existing LCPL initial records allow an exploratory feasibility check without new inference. On the opened 64-issue TEST, Mistral is correct on 52 and Gemma on 57. Gemma repairs eight Mistral errors but would spoil three Mistral successes; a hindsight best-of-two oracle reaches 60. Escalating the top 13 Mistral-entropy cases gives 55 correct, versus approximately 53 under budget-matched random escalation, but always using Gemma gives 57. The mean initial-state actor times are about 23 seconds for Mistral and 29 for Gemma, so a 20% route is roughly as slow as always using Gemma in this LCPL scoring regime. FIT and DEV show the same basic limitation. These opened-split calculations are exploratory and cannot be promoted to a new TEST result. Full repair may have a different cost ratio, but model handoff needs a pilot measuring complementary successes, harms, and total time before a costly formal study.

## A compact main-paper arc

1. **Question:** when a model is unsure of an agent decision, does that identify a useful intervention?
2. **Measurement:** define initial error, real-minus-neutral evidence value, and complete-policy uplift; show the one-read protocol and actor/evaluator boundary.
3. **Positive diagnostic result:** one table across seven checkpoints with action entropy, CES-U, and context, plus per-model error prevalence and a paired uncertainty analysis.
4. **Negative control result:** one shared-policy table with reads, rescues, harms, real-versus-neutral contrast, and source-logit ablation. Mark the MLX harmonization as sensitivity, not prospective confirmation.
5. **Mechanism:** show repairable headroom and why raw entropy fails to rank repairability conditional on error; do not treat five branches of one issue as independent.
6. **External test:** only add a full-repair claim after the two-model second-harness experiment is frozen and complete. If intervention stays flat, present the external diagnostic and negative control result without forcing a positive agent-improvement headline.

Selective escalation is a sensible future direction, but it is not by itself a novel claim: [model cascades](https://proceedings.mlr.press/v267/dekoninck25a.html), [step-level agent handoff](https://arxiv.org/abs/2610.07816), and [escalation-signal evaluations](https://arxiv.org/abs/2610.07354) already study related ideas. Our distinctive contribution would be a bounded native-logit signal evaluated at an agent decision, its incremental value over context and simpler confidence measures, an explicit benefit target, and paired cost/outcome controls.
