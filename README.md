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
  scipy.stats.pearson3.cdf and .sf return the opposite tail when skew is negative
      examples/quickstart/analysis.py:5: stats.pearson3.sf(1.2, skew)
      when      The shape parameter skew is negative; [...]
      fixed     in scipy 1.6.0
```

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
`pyproject.toml`, else from the environment that is active. `check --all` also lists defects in functions you do not
seem to call. `show ID` prints one entry with its evidence, `run ID` runs that evidence again on your machine (requires
`uv`).

## Status

**Not announced, because it failed its own audit.** After every condition and workaround had been rewritten as code, tested on
random inputs and attacked by a second author, two AI auditors checked a fresh random sample by rules that were fixed
beforehand ([audits/PROTOCOL.md](audits/PROTOCOL.md)). At most 6 of 60 entries were allowed to mislead a user. One auditor
found 24 such entries among the 45 it finished, the other 18 among 36: a workaround that fails in ordinary code, a condition
that is off for realistic inputs, a sibling function that is missing. They called one entry wrong altogether. So the defects
listed here are mostly real, but do not rely on the wording of a condition or on a workaround. Read the upstream report,
which every entry links, before you change a result. No human expert has audited the entries.

`uv run knownwrong stats` prints the current counts: entries, releases tested, open points and audits. Any number we
state about this project should come out of that command.

## What an entry is

Every entry is evidence that runs, not a note about a changelog:

* **Wrong where it should be wrong.** At least three calls that meet the stated condition. On every affected release
  the package gets all of them wrong. (Releases where only some go wrong are recorded as `partial`.)
* **Right where it should be right.** At least three near misses, similar calls just outside the condition. Every
  release, old and new, gets them right. So the condition is tested from both sides.
* **An independent answer.** The correct value is computed with the Python standard library only, never with the
  package itself and never by asking a newer version.
* **Measured ranges.** The evidence runs on every release that still installs, in a public workflow. The affected
  versions are what was observed, not what someone remembered.
* **Accepted upstream.** Only defects that the maintainers acknowledged and fixed. No differences of convention, no
  crashes, no security issues.

## What it is not

No finding does not mean that a result is right. It means that this database knows nothing about it. And a finding
does not mean that your result is wrong: read the condition.

Packages listed here are not worse than others. They are the ones whose maintainers keep a public record and fix
what they find.

## How entries are made

Language models draft the evidence from the upstream report and its fix. A draft counts for nothing until it behaves
as described above on real releases. A model from a different family then tries to reject it: is the old value really
indefensible, is the condition exact, did a warning give it away? What survives is measured on all releases in public
CI. This catches a lot, but not everything: running the evidence cannot show that the expected value was the right one to
expect. That needs people who know the package; [docs/human-audit.md](docs/human-audit.md) describes how. Corrections from
maintainers always win; see [CONTRIBUTING.md](CONTRIBUTING.md).

Code: Apache-2.0. Advisories: CC BY 4.0.
