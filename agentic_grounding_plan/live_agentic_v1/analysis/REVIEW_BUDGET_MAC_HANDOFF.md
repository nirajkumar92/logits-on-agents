# Fixed-budget error triage on the sealed Mac TEST runs

This is a retrospective analysis of the **existing** five-model, 64-issue
locked TEST results. It requires no new model inference and changes no frozen
controller or threshold. Keep issue-level labels and scores on the Mac. Share
only the aggregate table and validation checks.

For each model separately, join the sealed initial-decision evaluation to the
verified source actor by task ID and artifact receipt. Use `initial_error = 1`
when the initial five-file choice is wrong. Compute these pre-inspection risk
scores from the same saved actor state:

1. **Action entropy:** normalized entropy of the five-path
   `menu_only_no_note` distribution, before the free-form note.
2. **Inverse maximum probability:** `1 - max(path_probabilities)` from that
   same note-free distribution.
3. **Inverse margin:** `1 - (largest_probability - second_largest_probability)`
   from that same note-free distribution.
4. **CES-U:** the existing token-entropy score with that model's frozen FIT
   reference, with no TEST recalibration.
5. **Public context:** the existing FIT-trained context-only ridge prediction;
   do not use label-derived TEST features.

Use all 64 issues as the denominator, including any note that cannot receive
a CES-U score. Rank missing scores below finite scores; break exact ties by
ascending task ID. For each method, flag the top `ceil(64 * b)` issues for
`b = 0.10, 0.20, 0.30`, hence **7, 13, and 20 flags**. Report for each budget:

- initial errors caught;
- initially correct decisions flagged;
- error recall, `errors_caught / total_initial_errors`;
- alert precision, `errors_caught / flags`.

As validation, recompute the method AUROCs from the same rows and compare
action entropy, CES-U, and public context against the already sealed Mac TEST
diagnostic results. Report any disagreement before comparing review budgets.
Do not choose a preferred budget or scalar score by looking at TEST outcomes.
These counts measure triage only: they do not assume that review fixes an error.

The AMD analysis uses the identical 7/13/20 flag counts and tie/missing-score
rules. Its result is recorded in the manuscript's retrospective HIP table. A
seven-model version should be added only after the five Mac rows have been
computed and checked; mean AUROC cannot recover fixed-budget error capture.
