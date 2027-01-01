# Audits

Each file is one audit of a random sample of entries. `knownwrong stats` counts them.

| File | Entries | Drawn from | Auditor | How |
|---|---|---|---|---|
| `2026-12-23-a.csv` | 60, simple random sample, seed 20261223 | the 290 entries that had passed the internal review by then | an AI system (Gemini) | read the entry and the upstream discussion; ran 32 of the 60 |
| `2026-12-23-b.csv` | 50, stratified by package, seed 20261224 | all 318 entries at commit `3db7816` | another AI session (Gemini, a different mode) | ran all 50 on an affected and, where one exists, a fixed release; also ran each workaround and new edge cases |
| `2026-12-25-a.csv` | 45 of 60, simple random sample, seed 20261225 | all 311 entries at commit `f61b0425` | an AI system (Gemini), several sessions | rules in [PROTOCOL.md](PROTOCOL.md), written before the sample was drawn; own random inputs |
| `2026-12-25-b.csv` | 36 of the same 60 | the same | the same AI system in other sessions | the same |
| `2027-01-01-a.csv` | 60, simple random sample, seed 20270101 | the 64 verified core entries at commit `befba431` | an AI system (Gemini) | rules in [PROTOCOL.md](PROTOCOL.md); all 60 run on affected and fixed wheels with own random inputs, `probe`, and ordinary-code workarounds |
| `2027-01-01-b.csv` | 60, the same sample | the same | another AI mode (Gemini, independent sessions) | the same |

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


## 1 January 2027: the threshold was missed again

After narrowing the default database to a 64-entry verified core, replacing prose lines in `knownwrong check` with
code-generated expressions from `rule.py` and `measured.json`, and adding `knownwrong test-rules --blind` (commit
`befba431`), a fresh 60-entry random sample (`2027-01-01-sample.csv`, seed `20270101`) was audited to completion by
two independent AI auditor tracks running real affected and fixed wheels under [PROTOCOL.md](PROTOCOL.md):

| | clean | minor | major | reject | finished |
|---|---|---|---|---|---|
| Auditor A (`2027-01-01-a.csv`) | 18 | 15 | 27 | 0 | 60 of 60 |
| Auditor B (`2027-01-01-b.csv`) | 48 | 5 | 7 | 0 | 60 of 60 |

Neither audit found a single `reject` (`0` of `60` in both): every sampled core entry describes a genuine silent defect
accepted and fixed upstream. However, at most 6 `major` verdicts were allowed in each audit, and both exceeded the
threshold (`27` and `7`), so the database remains unannounced and is not published to PyPI or OSV.

Across the 60 entries:

* `28` entries were called `major` by at least one auditor (`6` by both, `21` only by Auditor A, and `1` only by
  Auditor B, which Auditor A called `minor`); `24` of `60` received the exact same four-way verdict, and `17` of the
  `18` entries called `clean` by Auditor A were also called `clean` by Auditor B (`0` called `major`).
* A separate static code-and-patch check from a different model family that could not execute package wheels marked
  only `6` of the same `60` entries `major` (`31 clean, 23 minor, 6 major, 0 reject`), missing `21` of Auditor A's `27`
  real-wheel `major` findings.
* Why `test-rules --blind` (`0` disagreements across `64 x 400` synthetic draws) still missed `28` real-wheel `major`
  verdicts:
  1. `cases.py:observed(p)` projected inputs onto fixed options or flattened outputs (such as `np.atleast_1d` hiding
     0-D vs 1-D shape changes, single-cell lookups hiding altered column names, or hardcoded `trend=None` /
     `ascending=True`).
  2. `rule.py:workaround(p)` performed hidden preprocessing or type conversions omitted from the prose workaround
     (such as appending unrequested `stats` rows, converting `DataFrame` inputs to NumPy arrays, or claiming lazy
     queries were unaffected when they still failed).
  3. Affected everyday sibling functions fixed in the same upstream pull request were missing from `symbols`, two
     named methods did not exist or were unaffected, or static `keywords` / `exclude_keywords` rules suppressed real
     affected calls (`rowvar=0`, `Series.rank(method='first', ascending=False)`, or inherited methods).
  4. Compact prose conditions misclassified more than 1 in 100 realistic calls on boundary regimes or leaked an
     internal dictionary key (`unit parameter`).

The verdicts are published as given; entries corrected after the audit are not relabelled in the CSV files.
