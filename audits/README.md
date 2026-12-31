# Audits

Each file is one audit of a random sample of entries. `knownwrong stats` counts them.

| File | Entries | Drawn from | Auditor | How |
|---|---|---|---|---|
| `2026-12-23-a.csv` | 60, simple random sample, seed 20261223 | the 290 entries that had passed the internal review by then | an AI system (Gemini) | read the entry and the upstream discussion; ran 32 of the 60 |
| `2026-12-23-b.csv` | 50, stratified by package, seed 20261224 | all 318 entries at commit `3db7816` | another AI session (Gemini, a different mode) | ran all 50 on an affected and, where one exists, a fixed release; also ran each workaround and new edge cases |
| `2026-12-25-a.csv` | 45 of 60, simple random sample, seed 20261225 | all 311 entries at commit `f61b0425` | an AI system (Gemini), several sessions | rules in [PROTOCOL.md](PROTOCOL.md), written before the sample was drawn; own random inputs |
| `2026-12-25-b.csv` | 36 of the same 60 | the same | the same AI system in other sessions | the same |

`accept`: publish as it is. `fix`: the defect is real, but the entry says something wrong or incomplete.
`reject`: the entry should not be here.

What they found, and what we make of it:

* The two audits disagree. Eleven entries were in both samples and only two got the same verdict. They had different
  instructions and the second was stricter, so this is not a clean experiment. But it means that neither number is
  a measured error rate.
* **No human expert has audited any entry yet.** [docs/human-audit.md](../docs/human-audit.md) describes how that is meant
  to work.
* The 23 December verdicts are recorded as they were given, including those we may contest. Since then every condition and
  workaround was rewritten as code, tested on random inputs and corrected where it broke; [PROTOCOL.md](PROTOCOL.md) and
  `2026-12-25-sample.csv` set up the 25 December two-auditor check on 60 drawn entries.
* Audit b found a fault in our measuring code: all evidence for one package ran in a single process, and packages keep
  global state, so entries changed each other's verdict. With one process per entry, 439 of 27,040 verdicts came out
  differently, in 26 of the 320 entries measured both times, and the affected range of 13 entries changed. All entries were measured again on
  23 December 2026. To list the changes: `python tools/compare_measurements.py 6263ed1b 0142eb91`.

## 25 December 2026: the threshold was missed

| | clean | minor | major | reject | finished |
|---|---|---|---|---|---|
| Auditor A | 7 | 13 | 24 | 1 | 45 of 60 |
| Auditor B | 6 | 12 | 18 | 0 | 36 of 60 |

At most 6 `major` were allowed in each. Both passed that long before the end, so the database is not announced, although
neither audit was finished: one session of A and two of B delivered nothing. Of the 52 entries that at least one auditor saw,
34 were called `major` or `reject` by at least one of them. On the 29 entries both saw, 12 verdicts are the same. Both auditors
are the same AI system, so they may share blind spots. The verdicts are published as given; entries corrected since then are
not marked.

What the `major` verdicts have in common: the code of the condition (`rule.py`) was often right while the sentence next to it
left out an exception that the code knows; workarounds worked through `workaround()` but not when typed from the text; and
functions that share the defect were missing from the list.
