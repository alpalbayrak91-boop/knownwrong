# Audit of 25 December 2026: rules fixed before the sample was drawn

**Why.** On 23 December two audits found that the text of most sampled entries was wrong or incomplete. Since then every
condition and workaround was written as code and tested on random inputs, and then a second author, who had not written the
entry, attacked it with random inputs of their own and corrected what broke. This audit asks whether that was enough.

**Sample.** `knownwrong sample 60 --seed 20261225` on the commit that adds the result file `2026-12-25-sample.csv`. The same 60
entries go to two auditors who work independently and do not see each other's verdicts. Withdrawn entries are not sampled.

**Procedure for each entry.** Read the text, the upstream report and the source of the fix before `rule.py`. Write a
`sample()` of your own that draws the inputs real users have, run it with `knownwrong test-rules --sampler` with two seeds, and
compare neighbouring calls with `knownwrong probe`. Try the workaround in ordinary code, not only through `workaround()`.

**Verdicts.** One per entry, the first that applies:

| Verdict | Meaning |
|---|---|
| `reject` | The entry should not be here: the old value was defensible, the maintainers did not accept the defect, the user is warned, or the released package never had it. |
| `major` | A user who follows the text is misled: on realistic inputs the condition is wrong for more than 1 in 100 calls, the workaround gives a wrong value or fails, a named function is not affected, or an everyday sibling that is affected is missing. |
| `minor` | Right for realistic inputs. Wrong only for contrived ones, or the wording is unclear. |
| `clean` | Nothing to correct. |

**Decision.** The database is announced only if, in each of the two audits, at most 6 of the 60 entries are `reject` and at most
6 are `major`. Otherwise it is corrected and audited again with a new sample. The verdicts are published either way, as given.

Both auditors are AI systems. This is not the audit by human experts described in [human-audit.md](../docs/human-audit.md), and it
does not replace it.
