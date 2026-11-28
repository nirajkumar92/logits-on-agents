# CES source-to-implementation audit

Status: pre-calibration audit for `lcpl_rank_matched_v4_modular`. The source is
`ces.pdf`, *Entropy Distribution as a Fingerprint for Hallucinations in
Generative Models* (arXiv:2605.28264v1). This audit was completed without
opening protected FIT outcomes, DEV data, or TEST material.

## Exact canonical construction in the source

Algorithm 1 on paper page 4 forms one empirical CDF by pooling every token
entropy from the admitted reference generations:

`F_R(z) = count(r <= z) / |R|`.

The pool is token weighted: a longer admitted generation contributes more
reference observations. Page 5 then defines

`CES(h) = sqrt(F_R(mean(h)) * F_R(max(h)))`.

The same token-level ECDF transforms both summaries. It is not canonical CES
to fit one distribution to report means and another to report maxima. The
inequality in Algorithm 1 is inclusive, so ties use `<=`.

The implementation in `calibration/pipeline.py` matches these details:

- `_reference_bundle` concatenates and sorts all member token entropies and
  records `length_weighted_token_pool: true`;
- `inclusive_ecdf` uses `bisect_right`, implementing inclusive ties;
- `canonical_ces` computes the arithmetic token-entropy mean and maximum and
  applies the same sorted reference to both;
- reference bundles are bound to one model, model execution regime, and menu
  stratum; they are never shared across models;
- FIT member issues are scored with their entire issue removed from the
  reference. New DEV and TEST issues use the frozen full-FIT reference.

The source experiments impose finite maximum generation lengths, use post-hoc
truncation, and state that every evaluable sequence with at least two tokens is
retained. Emitting an end-of-sequence token is therefore not a CES eligibility
condition. The live calibration code accepts a length-limited trace when it has
at least two aligned, finite native token-entropy records. It retains the
length-limit event as a diagnostic. Earlier actor artifacts use a stricter
producer-side flag; calibration revalidates their persisted trace rather than
discarding a valid sequence solely because that flag records truncation.

Automated tests cover the shared ECDF, inclusive ties, whole-issue leave-one-out
scoring, source-paper token-length weighting, and strict threshold ties.

## Source variants and their names in this study

The paper has two reference-membership regimes:

1. supervised CES, whose reference contains known non-hallucinated/faithful
   generations; and
2. unsupervised CES, whose reference contains all calibration generations and
   is explicitly contaminated.

The live study preserves that distinction:

- `CES-UNSUP` is the canonical primary CES comparator and uses every aligned,
  numerically valid FIT note with at least two token-entropy records, including
  notes that reach the fixed generation limit;
- `CES-FAITHFUL` is available only with a separately sealed independent
  faithfulness-label artifact whose adjudicators cannot see localization or
  evidence outcomes;
- `CES-ACTION` uses FIT notes whose initial file localization is correct. It is
  an application-specific, outcome-conditioned supervised ablation and is
  never described as the source paper's faithful-reference CES.

No independent faithfulness labels are silently inferred from task success.
If such labels are absent or the 60-issue/8-repository/2,000-token gate fails,
`CES-FAITHFUL` is reported unavailable.

Appendix E.7 of the source paper evaluates 44 statistic variants built from
ECDF-transformed mean, median, maximum, q25, and q75 summaries and reports that
the canonical geometric mean of mean and maximum ranks best in that study. The
current confirmatory controller registry does not re-search those 44 formulas
after observing this study's outcomes. It prespecifies canonical CES, raw mean
and maximum entropy, selected-token surprisal, action-space uncertainties, and
a fixed low-dimensional logit ridge. Other entropy summaries remain diagnostic
features. Any later exhaustive 44-formula analysis must be labeled exploratory
or frozen as a separate study version; it cannot replace a TEST method after
unblinding.

## Deliberate improvements over the source evaluation protocol

Paper page 6 states that all 500 samples in each source experiment are used both
to build the reference ECDF and to compute detection AUROC, with no held-out
partition. This study instead uses three disjoint roles:

- FIT constructs each model's token ECDF, feature standardization, ridge
  coefficients, and a finite threshold grid;
- DEV selects thresholds under fixed retrieval-budget, damage, and
  noninferiority constraints without refitting the ECDF or coefficients; and
- TEST applies the frozen artifacts once, on the same sealed issues for all
  five models.

FIT scores used for threshold-grid construction remove all tokens from the
scored issue. Learned-monitor diagnostics use leave-one-repository-out fits,
including fold-specific standardization. Repeated tokens never become
independent evaluation examples.

## Domain changes that prevent a direct theoretical transfer

The source task detects factual hallucination in a completed answer. The LCPL
task asks whether uncertainty available immediately before an agent's next
information-acquisition decision identifies when real file evidence will help.
These are not the same estimand. In particular:

- the scored sequence is a short, fixed pre-choice decision note rather than a
  final answer;
- the primary outcome is held-out policy uplift and real-evidence benefit over
  a token-matched placebo, not merely hallucination-label AUROC;
- a well-calibrated detector can still be useless when evidence has little
  causal benefit, and a useful retrieval controller need not be a good factual
  hallucination detector;
- the source assumes token entropies are conditionally i.i.d. from one
  non-hallucinated distribution. Agent notes can be serially dependent and the
  per-model reference pools several repositories and issue types;
- canonical CES supports nonempty traces, while the source's empirical
  benchmark retained generations with at least two tokens. Very short-note
  behavior is therefore reported by length and cannot inherit the paper's
  empirical claims.

Accordingly, CES is a normalized uncertainty rank in this study, not a
hallucination probability, a calibrated intervention-benefit probability, or a
certificate of factuality.

## Theory errata that constrain the final paper

The existing exact audit under `runs/20261014T204721.629152Z/code/math_review/`
identifies two limitations in Appendix B.2 of the source paper:

1. the published power statements mix `CES >= c` for true positives with
   `CES > c` for false positives; at atoms/ties no single threshold convention
   obtains both claims; and
2. the claimed tighter Eq. 29 bound applies a lower-tail Hoeffding argument at
   a cutoff that can exceed the alternative mean. A finite binomial
   counterexample violates Eq. 29 while leaving the broader Eq. 28 bound
   intact.

The live study therefore freezes one operational convention, `score >
threshold`, and makes no claim that the source paper's asymptotic Type-I/II
guarantees carry over to agent decisions. The random-length ECDF result and the
basic CES formula remain usable; empirical held-out policy effects must carry
the contribution.

## Adequacy and fail-closed behavior

For each model, canonical `CES-UNSUP` requires 90 usable FIT entropy traces, at
least eight repositories, and at least 3,000 reference tokens. A usable trace
has at least two aligned, finite native entropy records; reaching the fixed
generation limit does not discard it. These gates were frozen before formal
results. They are deliberately not weakened after seeing performance. If a
model misses them, CES is unavailable for that model; action-space metrics with
complete independent receipts may remain available. DEV cannot repair a failed
FIT reference, and TEST cannot change a reference, formula, direction, or
threshold.

This audit supports implementation fidelity. It does not assume that CES will
be the winning agentic controller; that question is answered only by frozen
held-out policy comparisons.
