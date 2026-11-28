# EVO-X2 ROCm handoff

## Purpose

This document is the operating brief for continuing the study on a GMKtec
EVO-X2 with an AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`). The immediate
goal is to add a validated Linux/ROCm inference and evaluation path, then run a
new large-model cohort without altering or contaminating the existing Mac/MLX
study.

The current Mac experiment and the AMD experiment are separate experimental
generations. Results may be compared or reported together only after each has
been calibrated and evaluated under its own sealed regime.

## Read before taking action

Read these files completely before editing code or starting a model:

1. `README.md`
2. `PORTABILITY.md`
3. `PROTOCOL.md`
4. `BENCHMARK_STRATEGY.md`
5. `protocols/LCPL_PROTOCOL.md`
6. `protocols/CALIBRATION_PROTOCOL.md`
7. `protocols/CALIBRATION_STABILITY_PLAN.md`
8. `protocols/LOGIT_METRIC_REGISTRY.md`
9. `protocols/LCPL_TEST_ANALYSIS_PLAN.md`
10. `protocols/CES_SOURCE_IMPLEMENTATION_AUDIT.md`
11. `protocols/LCPL_EXECUTION_DEVIATIONS.md`
12. `CODE_AUDIT_2026-11-22.md`

When documentation and code disagree, stop and record the discrepancy. Do not
silently choose the behavior that produces the more favorable result.

## Non-negotiable safeguards

- Do not access, inspect, summarize, copy into an actor-visible location, or
  use protected TEST labels or outcomes while developing the ROCm backend.
- Do not run TEST until the AMD model artifacts, prompts, parser, metric
  registry, FIT references, DEV-selected policies, evaluator, and analysis
  code have been sealed in a machine-readable freeze receipt.
- Do not reuse a Mac/MLX CES reference, feature standardization, learned model,
  threshold, or calibration artifact on ROCm.
- Do not overwrite the Mac generation, its model files, its trajectories, or
  its sealed receipts.
- Do not edit an existing sealed JSON artifact to replace an absolute path.
  Generate a new AMD-specific artifact and seal it as a new generation.
- Do not start an expensive FIT run until the complete logit-feature and
  sequential-state coverage audit passes on a smoke sample.
- Do not present a strong error predictor as an agent improvement unless the
  held-out policy comparison shows that acting on it improves decisions.
- Do not choose models, metrics, thresholds, task exclusions, or reporting
  directions after viewing TEST outcomes.
- Preserve every completed denominator item. Failures, malformed generations,
  timeouts, and unavailable metrics remain explicit outcomes.

## Canonical project boundary

All new source code, configuration, receipts, model manifests, experiment
outputs, and documentation must remain under `live_agentic_v1/`. Do not create
a parallel project beside this directory.

Use the following generation identifier unless a superseding protocol gives a
more specific version:

```text
lcpl_rocm_large_models_v1
```

Suggested locations:

```text
models/backends/                 backend interface and implementations
model_assets/rocm/               downloaded weights; excluded from Git
environment/rocm/                Linux/ROCm lock and machine receipt
manifests/rocm/                  AMD-specific relative-path manifests
runs/lcpl_rocm_large_models_v1/
calibration_outputs/lcpl_rocm_large_models_v1/
analysis_outputs/lcpl_rocm_large_models_v1/
protected_evaluator/lcpl_rocm_large_models_v1/
```

Leave `models/mlx_adapter.py` and all frozen Mac code behavior intact. New code
must call the same higher-level harness through a backend interface rather than
copying the harness into an AMD-specific fork.

## What is portable and what is not

Reusable without changing the scientific question:

- task definitions and actor-safe problem text;
- frozen FIT/DEV/TEST membership, subject to a new path-safe sealed manifest;
- prompts, parsing rules, evidence-window construction, branch definitions,
  policy definitions, calibration formulas, and analysis estimands;
- the clean source repositories after their commit and content hashes pass;
- the modular harness, calibration, evaluation, and reporting logic;
- tests that do not assume MLX or macOS.

Not portable as executable artifacts:

- `pilot/.venv` or any other macOS virtual environment;
- MLX/Metal model checkpoints as the ROCm inference format;
- the macOS `sandbox-exec` protected evaluator;
- runtime receipts naming macOS, Apple Metal, MLX, or absolute `/Users/...`
  paths;
- Mac calibration references or policy thresholds.

The large source cache and model weights should be downloaded or transferred
outside Git, then verified against a checksum manifest. Keep unpublished TEST
material outside the development checkout until the ROCm implementation is
frozen.

## Verified repository boundary

The source-only GitHub export was audited on 2026-11-28 against the live Mac
tree. The audit used checksums rather than filenames alone. Every source file
hashed by the current action-aware FIT/DEV runtime is tracked in Git:

- all 10 files recorded by `action_aware/unified_fit.py`;
- all 12 files recorded by `action_aware/runner.py`;
- the FIT, DEV, calibration, literature-controller, and reporting modules;
- the actor-safe FIT/DEV catalog and per-task public menus; and
- the tests and protocols that define the comparison contract.

From the Git checkout, the comparison-specific CPU suite completed with 47
passing tests:

```bash
python -m pytest -q \
  agentic_grounding_plan/live_agentic_v1/tests/test_action_aware.py \
  agentic_grounding_plan/live_agentic_v1/tests/test_logit_agent_fit.py \
  agentic_grounding_plan/live_agentic_v1/tests/test_logit_agent_dev.py \
  agentic_grounding_plan/live_agentic_v1/tests/test_literature_controllers.py \
  agentic_grounding_plan/live_agentic_v1/tests/test_calibration_pipeline.py
```

For the present study, the relevant execution and comparison path is:

```text
action_aware/unified_fit.py or action_aware/runner.py
  -> runtime/formal_runner.py
  -> models/loader.py plus a validated native-logit backend
  -> action_aware/evaluation.py and evaluation/formal.py
  -> analysis/logit_agent_fit/
  -> analysis/logit_agent_dev/
  -> analysis/literature_controllers/
```

This verification means that the comparison *implementation* is present. It
does not mean that a Git clone contains the large or private experiment
inputs. Before reproducing the comparison, the receiving agent must either
recreate or securely transfer and verify:

1. clean task source trees at the catalogued commits;
2. model weights and tokenizer assets at the pinned revisions;
3. AMD-specific preflight and model receipts;
4. evaluator-private FIT/DEV labels and outcome material, kept outside the
   actor-visible checkout; and
5. generated FIT freezes, DEV contracts, runs, and analysis outputs for the
   new experimental generation.

The private FIT/DEV evaluator bundle is required to score a newly collected
model block. It is not source code and is deliberately absent from Git. The
locked TEST registry and TEST evaluator material must not be transferred to
the AMD development checkout before the pre-TEST freeze.

Several older engineering-smoke modules remain in the tree for provenance:
`live_harness.py`, `core/episode.py`, `counterfactual_runner.py`, and the
macOS command runner in `protected_evaluation.py`. Those modules use the
historical mini-SWE-agent 2.4.6 checkout at commit
`04d809ceab9df28f9adaed044884180159172930` and the macOS
`sandbox-exec` environment. They are not imported by the current action-aware
FIT/DEV comparison. Do not make the AMD study depend on those legacy paths;
implement the backend and Linux evaluator behind the current modular path.

Accordingly, a full unfiltered test discovery on a bare source clone may
classify legacy mini-SWE/macOS tests as unavailable until those historical
dependencies are supplied. That is distinct from a failure of the current
comparison suite. Record this distinction rather than weakening or deleting
either set of tests.

## Operating-system and environment setup

Prefer a supported Ubuntu release installed directly on the machine. Use the
current AMD compatibility matrix for `gfx1151`; do not guess a ROCm/PyTorch
combination. Record:

- operating-system release and kernel;
- BIOS version and configured GPU/shared-memory aperture;
- CPU, GPU architecture, installed RAM, storage, and power mode;
- ROCm, HIP runtime, compiler, PyTorch, Transformers, tokenizer, and inference
  engine versions;
- all relevant environment variables and container image digests;
- the exact Python lock used by analysis and by each inference backend.

Create a Linux/ROCm lock under `environment/rocm/`. Do not modify the recorded
Mac lock to make it appear cross-platform.

Before model work, run CPU-only unit tests and classify every failure as one of:

1. genuine portable-code failure;
2. expected MLX/macOS-only test;
3. missing AMD implementation;
4. environment/setup failure.

Never make a test pass by weakening a scientific invariant.

## Backend selection is an experiment

Do not assume that one server is best. Compare at least these paths on the same
instruction-tuned validation model and identical tokenized prompts:

1. direct Hugging Face Transformers on ROCm as the correctness reference;
2. vLLM on ROCm;
3. SGLang on ROCm;
4. llama.cpp using HIP/ROCm, with Vulkan only as a documented fallback.

The provisional order is vLLM first, SGLang second, and llama.cpp as the
large-quantized-model fallback. Evidence, not this provisional order, chooses
the production backend.

For each backend measure:

- supported model and quantization formats;
- exact tokenizer and chat-template agreement;
- top-token and selected-token probability agreement with the reference;
- entropy and other sufficient-statistic agreement;
- repeatability under identical inputs;
- prompt-processing and generation tokens per second;
- peak shared memory, host memory, and disk use;
- batch-one latency and a small concurrent workload;
- repeated-prefix performance for the real agent branching pattern;
- overhead of capturing the registered logit statistics;
- failure behavior, resumability, and output sealing.

Disable speculative decoding during probability validation. Hold request order
and batch structure fixed. Do not mix output from different backends inside one
calibration regime.

## Native-logit measurement contract

The uncertainty input is the model's native, full-vocabulary distribution from
the same forward pass used to emit or score the decision. It must be captured
before sampling temperature, top-k, top-p, grammar masking, repetition
penalties, or other sampling transformations.

For token entropy, promote the unmodified logits to float32 and normalize over
the full vocabulary. Greedy decoding does not convert the predictive
distribution into a point mass. A top-k approximation may be studied as a
separately named ablation but must never be labeled canonical CES.

Compute and persist the complete scalar sufficient-statistic registry in
`protocols/LOGIT_METRIC_REGISTRY.md`. In particular, retain the registered
entropy, selected-token surprisal, maximum probability, probability and logit
gaps, varentropy, Renyi-2 entropy, selected-token rank, top-5/top-20 mass,
alignment fields, token identifiers, and sequence positions.

For action decisions, preserve the complete candidate probability vectors and
rotation-aligned outputs required by the registry. Capture the note-free and
note-conditioned distributions and the required pre-inspection and
post-inspection states. Keep real-evidence and token-matched-placebo branches
distinct.

Do not transmit or persist a full vocabulary vector for every generated token
unless it is part of a small validation sample. Production collection should
calculate the registered reductions inside the inference process and return
the scalar sufficient statistics. This avoids enormous JSON responses without
discarding information required by the frozen metric family.

Before formal FIT, create an automated coverage receipt proving that every
registered zero-extra-pass metric can be reconstructed from the saved
artifacts. Any metric requiring multiple generations or additional forward
passes belongs to a separately costed experiment.

## Correctness validation gate

Before any large-model FIT collection, one smaller instruction-tuned model must
pass all of the following:

- tokenizer IDs and rendered chat templates are explicitly recorded;
- raw-logit shape, vocabulary size, dtype, finite-value checks, and token
  alignment pass;
- selected-token log probabilities and entropy match the direct Transformers
  reference within a declared numerical tolerance;
- repeated identical requests show an acceptably small and reported metric
  variance;
- action labels are single-token where required or are scored with the frozen
  multi-token rule;
- note-free, note-conditioned, real-evidence, and neutral branches are all
  retained and distinguishable;
- a resume produces no duplicate episode and does not overwrite a completed
  artifact;
- all backend, model, tokenizer, prompt, and quantization hashes appear in the
  receipt;
- protected labels are absent from model-visible inputs and development logs.

If this gate fails, fix the backend and repeat only the barred engineering
smoke. Do not proceed to FIT.

## Linux protected evaluator

The macOS evaluator cannot be assumed to work on Linux. Implement and qualify
a Linux isolation layer, preferably with a pinned Docker or Podman image. It
must provide:

- no network access during actor execution and protected scoring;
- fresh, content-verified repository workspaces;
- explicit CPU, memory, process, file, and wall-time limits;
- actor access only to public task material and allowed repository state;
- evaluator-only access to labels, gold material, and protected commands;
- immutable input hashes and append-only receipts;
- retained stdout, stderr, exit status, timeout, and resource-limit outcomes;
- public/base/gold qualification before an issue becomes evidence-eligible.

Develop and test the adapter using barred engineering tasks. Do not copy the
protected TEST bundle into the development checkout merely to test file paths.

## Large-model progression

Use instruction-tuned checkpoints. Start with a model small enough to validate
quickly, ideally an exact or closely corresponding 7B checkpoint already used
in the Mac study. Then progress approximately through:

1. 7B validation;
2. 12B--14B;
3. 27B--32B;
4. 70B at an explicitly recorded quantization;
5. 100B-class only if memory, speed, and the scientific value justify it.

Do not describe quantized inference as full precision. Record the original
repository, immutable revision, local file hashes, quantizer, bit width, group
size, compute dtype, KV-cache dtype, context limit, and chat-template hash.

The 70B/100B experiments may use a different backend from the smaller models
only if each backend/model/quantization combination is treated as a distinct
calibration regime and the reason is reported.

## Experimental sequence for every model

The required order is:

1. barred engineering smoke and native-logit preflight;
2. FIT actor collection on the frozen FIT issues;
3. protected FIT outcome opening and per-model calibration;
4. FIT-only calibration-size and stability diagnostics;
5. outcome-blind DEV actor collection;
6. protected DEV evaluation and policy selection under the frozen rules;
7. a machine-readable pre-TEST freeze;
8. one locked TEST application;
9. prespecified analysis and paper artifact generation.

FIT, DEV, and TEST must be disjoint. FIT constructs CES references, feature
standardization, and learned monitors. DEV selects thresholds and policies but
does not refit the CES reference or learned coefficients. TEST changes nothing.

Calibration is separate for every model and execution regime. A new backend,
weight revision, quantization, tokenizer policy, prompt, scored span, or logit
convention creates a new regime.

## Required comparisons

Do not report only the best logit method. Preserve the comparison contract in
the frozen analysis plan, including:

- no guidance;
- always inspect real evidence;
- token-matched placebo;
- budget-matched random inspection;
- context-only control;
- each registered standalone logit comparator;
- learned logit-only and context-plus-logit monitors;
- acquisition, acceptance, and end-to-end composition as separate questions.

The main distinction is between predicting an error and improving the agent.
AUROC/AUPRC are diagnostic. Headline claims require held-out policy uplift,
information-specific uplift over placebo, recoveries, harms, intervention
counts, and uncertainty intervals.

## Git and artifact handling

Work on a dedicated branch such as `rocm-port`. The source repository should
remain private while the paper and TEST data are unpublished.

Do not commit:

- model weights;
- virtual environments;
- source-repository caches or mutable workspaces;
- protected evaluator labels or gold material;
- active run directories;
- logs, Python caches, or LaTeX build intermediates.

Do commit:

- source code, tests, protocols, and documentation;
- Linux/ROCm environment definitions;
- actor-safe manifests;
- artifact download or transfer recipes;
- checksum manifests for excluded assets;
- small public preflight and reproducibility receipts that reveal no protected
  outcome.

Never use `git clean`, destructive checkout commands, or bulk path replacement
against copied experiment artifacts. Preserve unfamiliar files until their
scientific role is understood.

## Reporting and communication

Keep an append-only implementation log describing:

- every portability change;
- backend experiments and rejected alternatives;
- numerical discrepancies and their resolution;
- deviations from the Mac study;
- failed or interrupted runs;
- performance measurements;
- hashes of every formal input and output.

Report conclusions in plain language. Clearly separate:

1. whether a metric predicts an initial mistake;
2. whether it helps choose evidence;
3. whether post-inspection logits help accept or reject that evidence;
4. whether the composed policy improves final decisions.

Do not update the main paper with exploratory or partially audited AMD numbers.
Generate provisional tables under the AMD analysis directory until the cohort
passes its integrity checks.

## Completion criteria

The ROCm port is ready for expensive experiments only when:

- a fresh clone can recreate the environment from documented inputs;
- no executable dependency points to `pilot/.venv`, MLX, Metal,
  `/usr/bin/sandbox-exec`, or an absolute Mac path;
- the same high-level harness runs through the backend interface;
- the full-logit and action-probability validation gate passes;
- the Linux protected evaluator passes qualification;
- the metric-coverage audit proves that formal FIT will not need to be rerun
  merely to calculate a prespecified zero-extra-pass metric;
- smoke artifacts and tests are sealed and independently rechecked;
- TEST remains unopened;
- the exact large-model cohort and order are written down before formal FIT.

After those conditions hold, start the smallest formal model first and inspect
its FIT/DEV integrity before committing the machine to 70B or 100B runs.

## First-session deliverables for the receiving agent

Do not begin by downloading the largest model. The first work session should
end with a written, evidence-backed porting report containing:

1. the detected EVO-X2 hardware, BIOS/shared-memory configuration, operating
   system, kernel, ROCm device visibility, and available disk space;
2. a dependency map identifying every remaining MLX, Metal, macOS sandbox,
   absolute-path, or Mac-virtual-environment assumption;
3. the exact source commit and a clean Git status;
4. a proposed backend interface that preserves the existing harness and data
   schema;
5. installation plans for Transformers, vLLM, SGLang, and llama.cpp that use
   mutually isolated environments or containers where necessary;
6. a small-model validation matrix with correctness, repeatability, memory,
   and performance acceptance thresholds;
7. the design of the Linux protected evaluator and how TEST material will
   remain unavailable during development;
8. a list of all new AMD-specific manifests and receipts that must be created;
9. an estimate of FIT, DEV, and TEST wall time for each proposed model class;
10. explicit blockers and unresolved scientific decisions.

Only after that report is reviewed should the agent implement the backend and
run the barred smoke validation. This order prevents days of inference from
being spent on an unvalidated probability path or an experiment that cannot
support the paper's claims.
