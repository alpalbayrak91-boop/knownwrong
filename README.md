# knownwrong

Scientific Python packages sometimes return a wrong number without an error. When that is discovered, it gets fixed
in the next release and mentioned in a changelog. Everyone who still has the old release keeps the wrong number and
hears nothing.

`knownwrong` is a database of such defects, and a checker that tells you whether your code calls one of them in the
version you have.

## Try it

You need [uv](https://docs.astral.sh/uv/) (and `git` if cloning; or use the tarball URL below in minimal containers
such as `python:3.11-slim`). Nothing is installed permanently, and your code is read, not run.

```
git clone https://github.com/alpalbayrak91-boop/knownwrong && cd knownwrong
uv run knownwrong check examples/quickstart
```

```
KWR-2026-0001  scipy 1.5.4  LIKELY
  scipy.stats.pearson3.{cdf, sf, logcdf, logsf, +4}  [wrong probability]
      examples/quickstart/analysis.py:5: stats.pearson3.sf(1.2, skew)
      rule      (f in ('cdf', 'sf', 'logcdf', 'logsf') -> k <= -1.6e-05 or _strictly_beyond(p)) or
                (f == 'pdf' -> abs(k) == 2.0 and _strictly_beyond(p)) or (f == 'logpd... [169/169
                wrong on 1.5.4, 231/231 other right]
      witness   1.5.4: P(peak below 250) = 0.8970; P(peak above 600) = 0.9380  |  1.6.0: P(peak
                below 250) = 0.1030; P(peak above 600) = 0.0620  (example.py)
      fixed     in scipy 1.6.0  (affected: 1.3.2 to 1.5.4, 9 releases)
      code-fix  pearson3.expect(lambda x: x, args=(k,), lb=lo, ub=hi, conditional=True);
                pearson3.expect(lambda x: x, args=(-k,), lb=-hi, ub=-lo, conditional=... [169/169
                right on 1.5.4; rule.py]
```

Every line printed by `check` comes from executed code and measurements (`rule.py` AST, `example.py` outputs,
`tested.json` counts and `measured.json` version sweeps), never from freehand prose.

That example prints `p = 0.9090` with scipy 1.5.4 and `p = 0.0910` with a current scipy, without a warning in either:

```
uv run --no-project --python 3.8 --with scipy==1.5.4 python examples/quickstart/analysis.py
uv run --no-project --python 3.12 --with scipy python examples/quickstart/analysis.py
```

On your own project (works even without `git` installed):

```
uvx --from https://github.com/alpalbayrak91-boop/knownwrong/archive/refs/heads/main.tar.gz knownwrong check .
```

Or install directly into an existing Python environment (`python >= 3.11`) with `pip`:

```
pip install https://github.com/alpalbayrak91-boop/knownwrong/archive/refs/heads/main.tar.gz
knownwrong check .
```

It takes the versions from your lock or requirements file, else from the project's `.venv`, else from exact pins in
`pyproject.toml`, else from the active environment. By default `check` uses the verified core (64 balanced entries across
9 packages, at most 8 per package); pass `--unverified` to include the remaining 247 measured entries that have not yet
passed the blind text-to-code gate. `check --all` also lists defects in functions you do not seem to call. `show ID`
prints one entry with its evidence, and `run ID` runs that evidence again on your machine (requires `uv`).

## Status

**Not announced: the narrowed 64-entry core missed the `<= 6 major` audit threshold on 1 January 2027.** On 25 December 2026 two AI auditors
checked a random sample of the full 311-entry database under fixed rules ([audits/PROTOCOL.md](audits/PROTOCOL.md)):
at most 6 of 60 entries were allowed to mislead a user, and the auditors found 24 among 45 and 18 among 36
([audits/2026-12-25-a.csv](audits/2026-12-25-a.csv), [audits/2026-12-25-b.csv](audits/2026-12-25-b.csv)) due to prose
conditions omitting code exceptions, prose workarounds failing in ordinary code, and missing affected sibling functions.

Since then:

* The default database was narrowed to a balanced **64-entry verified core** (`verified = true`, capped at 8 entries per
  package across `scipy`, `scikit-learn`, `statsmodels`, `pandas`, `polars`, `sympy`, `numpy`, `xarray` and `networkx`),
  keeping the remaining 247 live entries separate behind `--unverified`.
* `knownwrong check` was changed to print expressions and counts extracted directly from `rule.py`, `example.py`,
  `tested.json` and `measured.json` instead of prose sentences.
* `knownwrong test-rules --blind` was added so a second agent translates `applies()` and `workaround()` from the prose
  alone and runs them differentially against `rule.py` and `cases.py` on real affected wheels, alongside sibling-function
  checks with `knownwrong probe`.

On 1 January 2027 two independent AI audits ran all 60 entries of a fresh random sample of that 64-entry core
(`seed 20270101`, commit `befba431`) on affected and fixed wheels under [audits/PROTOCOL.md](audits/PROTOCOL.md):
neither found any `reject` (`0` of `60` in both), confirming all sampled defects upstream, but they found `27` and
`7` `major` entries ([audits/2027-01-01-a.csv](audits/2027-01-01-a.csv),
[audits/2027-01-01-b.csv](audits/2027-01-01-b.csv); details in [audits/README.md](audits/README.md)), above the
`<= 6 major` threshold. The database therefore remains unannounced and is not uploaded to PyPI or OSV. Read the
upstream report linked in every entry before changing a scientific result. No human domain expert has audited the
entries.

`uv run knownwrong stats` prints the current counts: verified core and total entries, releases tested, open points and
past audits. Any number stated about this project comes out of that command.

## What an entry is

Every entry is evidence that runs, not a note about a changelog:

* **Wrong where it should be wrong.** At least three calls that meet the stated condition. On every affected release
  the package gets all of them wrong. (Releases where only some go wrong are recorded as `partial`.)
* **Right where it should be right.** At least three near misses, similar calls just outside the condition. Every
  release, old and new, gets them right. So the condition is tested from both sides.
* **An independent answer.** The correct value is computed with the Python standard library only, never with the
  package itself and never by asking a newer version.
* **Measured ranges.** The evidence runs on every release that still installs, in a public workflow. The affected
  versions are what was observed across 575 package releases, not what someone remembered.
* **Accepted upstream.** Only defects that the maintainers acknowledged and fixed. No differences of convention, no
  crashes, no security issues.

## Related work

Other projects examine silent defects and audit records in scientific software from complementary angles:

* **[trapbench](https://github.com/h-a-forster/trapbench)** evaluates whether coding agents notice when a library call
  silently returns a wrong answer on paired trap and clean tasks.
* **[Bunsen](https://bunsen.science/audits/software/)** publishes machine-readable software audit advisories across
  scientific packages, including `pandas` and `scipy`.

`knownwrong` focuses on version-measured silent wrong-answer ranges across 575 released wheels (311 live entries, 64 in
the default verified core), pairing each entry with an executable standard-library oracle (`cases.py`) and random-input
predicate and workaround tests (`rule.py`).

## What it is not

No finding does not mean that a result is right. It means that this database knows nothing about it. And a finding
does not mean that your result is wrong: check whether the rule holds on your inputs.

Packages listed here are not worse than others. They are the ones whose maintainers keep a public record and fix
what they find.

## How entries are made

Language models draft the evidence from the upstream report and its fix. A draft counts for nothing until it behaves
as described above on real releases, passes random-input testing (`test-rules`), and, for verified core entries, matches a
blind text-only implementation (`test-rules --blind`). What survives is measured on all releases in public CI. Running
the evidence still cannot prove that the expected value was the right domain quantity to expect; that needs people who
know the package ([docs/human-audit.md](docs/human-audit.md)). Corrections from maintainers always win; see
[CONTRIBUTING.md](CONTRIBUTING.md).

Code: Apache-2.0. Advisories: CC BY 4.0.
