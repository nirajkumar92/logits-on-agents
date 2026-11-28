# CES theory and implementation audit

Status: independently derived audit for the live-agent redesign.  Page and
equation references below refer to `../../../ces.pdf` (arXiv:2605.28264v1).

## Canonical method

The source paper defines one score and two reference constructions.  Given a
calibration collection `D` of token-level predictive entropies,

`F_D(z) = (1/N) sum_{h in D} sum_t 1[h_t <= z]`,

and a new entropy trace `h`,

`CES(h) = sqrt(F_D(mean(h)) F_D(max(h)))`.

The supervised construction uses oracle-faithful calibration generations
(Algorithm 1 and Eq. 3, p. 4).  The unsupervised construction uses all
calibration generations and is a contamination approximation (Proposition 1,
p. 5).  The 44 combinations in Appendix E.7 are ablations, not alternative
canonical definitions.

The completed implementation in `../study` matches this arithmetic: native
full-vocabulary entropy, non-EOS tokens, an inclusive empirical CDF, and the
geometric mean.  The defect in the previous project was not the CES formula;
it was using a detached reporting regime to answer an online-control question.

## Exact geometry

Let `u = F_D(mean(h))` and `v = F_D(max(h))`.  Since `mean(h) <= max(h)` and a
CDF is monotone,

`0 <= u <= v <= 1`, and `u <= CES <= min(v, sqrt(u))`.

For any `0 < tau < 1`,

`{u > tau} subset {CES > tau} subset {u > tau^2}`.

CES is therefore a soft AND with a mean bottleneck.  It is not an OR-style
tail alarm: even `v = 1` cannot trigger at `tau` unless `u > tau^2`.  In log
space it averages the two log-ranks, not the raw entropies.

CES is invariant to token permutation, exact replication of a trace, and a
common positive affine entropy transformation applied to both calibration and
test.  It is not invariant to nonlinear transforms, tokenization, padding,
boilerplate, or a change of scored span.  It cannot distinguish traces with the
same mean and maximum, regardless of their order or internal shape.

## Length and maximum saturation

For iid continuous faithful token entropies, `V_m = F_D(max(h))` has the ideal
population law `Beta(m,1)`.  Consequently,

- `E[V_m] = m/(m+1)`;
- `median(V_m) = 2^(-1/m)`;
- `P(V_m >= q) = 1 - q^m`.

Thus the maximum factor approaches one with length.  At `q=.99`, its chance of
exceeding `q` is about 9.6% for 10 tokens, 39.5% for 50, 63.4% for 100, and
92.4% for 256.  In the previous held-out report experiment, median calibrated
maximum factors were approximately .988--.994.  In that regime CES was nearly
a monotone square-root transform of the calibrated mean.

This behavior is especially problematic for a sparse agent error: one critical
uncertain argument inside a long low-entropy action can be diluted in the mean,
while the faithful maximum is already near one.  The live study therefore also
tests localized/rolling entropy and finite action-choice uncertainty.

## What calibration means

The CDF converts token entropy to a rank relative to a model- and regime-
specific token pool.  For multi-token sequences, neither calibrated summary is
null-uniform and their geometric mean is neither a p-value nor a probability of
hallucination.  A separate DEV stage is needed to turn any score into an
operating rule.  A second, causal calibration is needed to decide whether an
evidence check has positive value.

Empirical CDFs have atoms.  The deployed convention in this project is always
strict `score > threshold`.  Ties, values at zero/one, and the reference pool's
task membership are retained in artifacts.  Token pooling is length-weighted;
tokens and repeated turns are not independent calibration tasks.

## Corrections to inherited theoretical claims

The following issues constrain what the new paper may claim.

1. **Reversed Hoeffding tail.**  Theorem 5, Eq. 29/33 (pp. 18--19) uses a
   lower-tail Hoeffding bound when its cutoff is above the alternative mean.
   The claimed tighter TPR bound is false.  The saved exact counterexample in
   `../math_review/audit.txt` has actual failure probability .211435 while the
   claimed upper bound is .0004796.
2. **Two threshold conventions.**  The consistency presentation uses `>=` for
   TPR and `>` for FPR.  With atoms or empirical-CDF ties these are different
   classifiers.  One convention plus a strict population score margin is
   required.
3. **Stronger separation than the prose suggests.**  The displayed
   consistency interval requires both an upward mean shift and a larger right
   endpoint.  A tail-endpoint shift alone is not the stated guarantee; when the
   maximum saturates, separation is mean-driven.
4. **Serial dependence and KS.**  Appendix E.3's claim that ordinary KS type-I
   validity survives serial dependence because KS is distribution-free is
   false.  Ordinary KS/DKW calibration requires iid observations or a valid
   dependence-aware replacement.
5. **Scope of DKW.**  The random-length DKW result and CES perturbation bound
   control approximation of the token CDF/score under their assumptions.  They
   do not guarantee report-level error, TEST false-positive rate, or online
   intervention utility.
6. **Smaller textual errors.**  Proposition 4 says `1-alpha` where its premise
   uses `1-delta`; Lemma 2(b)'s proof uses `mu_1` where the exponent requires
   `mu_0`; and the source paper's reported AUROCs reuse the same 500 samples
   that construct the reference, so they are in-sample rankings.

These findings do not invalidate computing CES.  They rule out inheriting an
end-to-end guarantee for adaptive agents.

## Safe finite-sample statement

Assume iid entropies in `[0,B]`.  Under a faithful distribution with mean
`mu_0`, choose `r > mu_0`.  Under an alternative with mean `mu_1` and right
endpoint `zeta_1`, choose `a < mu_1` and `b < zeta_1`.  If one threshold obeys

`sqrt(F_0(r)) < tau < sqrt(F_0(a) F_0(b))`,

then the same strict alarm rule `CES > tau` satisfies

`P_0(CES > tau) <= exp(-2m(r-mu_0)^2/B^2)`,

and

`P_1(CES > tau) >= 1 - exp(-2m(mu_1-a)^2/B^2) - F_1(b)^m`.

For an empirical reference, a uniform CDF error `epsilon` perturbs CES by at
most `sqrt(2 epsilon)` under the source paper's general bound.  A nonempty
margin after that perturbation, plus the calibration-event failure probability,
is required.  This idealized result still does not address sequential state
shift or the causal value of checking.

## Agentic implication

CES can serve as a cheap score after an action packet is generated and before
its command executes.  It cannot by itself identify which premise is wrong,
which fact to retrieve, or whether checking will help.  Those require a fixed
intervention plus either localization, candidate-fact counterfactual scoring,
or a learned value-of-checking monitor.  The decisive experiment is therefore
closed-loop uplift at matched intervention cost, with canonical CES retained as
one prespecified logit feature and trigger.
