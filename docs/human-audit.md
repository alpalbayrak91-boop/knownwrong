# How a human audit works

The entries are drafted by language models and checked by running them. Running shows that a release returned
something other than `expected()`. It cannot show that `expected()` is the right thing to expect, that the condition is
described correctly, or that a careful user would call the old value wrong. That takes a person who knows the package.

1. **Draw.** `knownwrong sample 60 --seed SEED` prints an empty review sheet for the 60-entry main audit (smaller spot-checks, e.g. `knownwrong sample 40 --seed SEED`, use the same command). The seed is announced in an issue before the
   sample is drawn, and no entry is swapped afterwards.
2. **Review alone.** Every entry in the sample is read by two people who do not see each other's sheet, nor the AI
   audits in `audits/`. They get the entry page and the upstream report. `knownwrong run ID` runs the evidence.
3. **Answer five questions**, then give a verdict:
   * Is the old value wrong, rather than a different convention?
   * Is `expected()` right, and computed independently of the package?
   * Does the condition say when it happens, neither too narrow nor too broad?
   * Does the workaround work on an affected release?
   * Did a warning give it away?
4. **Verdict.** `accept`, `fix` (the defect is real, the entry is wrong or incomplete somewhere) or `reject`, with one
   sentence and the minutes it took.
5. **Publish.** Both sheets go into `audits/` as they are, then the comparison: person against person, person against AI.
   Disagreements are listed, not averaged away. Reviewers are named only if they want to be.
6. **Repair.** Entries judged `fix` are corrected, those judged `reject` are withdrawn, with the reason in the record.

Status: this has not been done yet. If you know one of these packages well and want to review a few entries, open an
issue.

The statistical estimators, population weighting, out-of-scope Manski bounds, and small-package Clopper-Pearson intervals are pre-registered in [docs/analysis-plan.md](analysis-plan.md).
