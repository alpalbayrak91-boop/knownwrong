# knownwrong

Scientific Python packages sometimes return a wrong number without an error. When that is discovered, it gets fixed
in the next release and mentioned in a changelog. Everyone who still has the old release keeps the wrong number and
hears nothing.

`knownwrong` is a database of such defects, and a checker that tells you whether your code calls one of them in the
version you have.

```
$ uvx --from git+https://github.com/alpalbayrak91-boop/knownwrong knownwrong check .

KWR-2026-0001  scipy 1.5.4  LIKELY
  pearson3.cdf and pearson3.sf return each other's value when the skew is negative
      analysis.py:12: stats.pearson3.sf(1.2, -0.8)
      when      The skew parameter of scipy.stats.pearson3 is negative.
      fixed     in scipy 1.6.0
```

**Status: being built.** The first entries are in, measurements are running, the format may still change.

## What an entry is

Every entry is evidence that runs, not a note about a changelog:

* **Wrong where it should be wrong.** At least three calls that meet the stated condition. On every affected release
  the package gets all of them wrong.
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
CI. Corrections from maintainers always win; see [CONTRIBUTING.md](CONTRIBUTING.md).

Code: Apache-2.0. Advisories: CC BY 4.0.
