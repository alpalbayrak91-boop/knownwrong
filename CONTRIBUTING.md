# Contributing

## What belongs here

A released version of a package returned an incorrect value from valid input, through its public API, without
raising an error, and the maintainers accepted that and fixed it (or confirmed it, for defects that are still open).

Not here: crashes and exceptions, slow code, wrong documentation, random or timing-dependent results, results that
depend on one platform, private functions, security issues, and differences of convention. If a careful user could
have expected the old value, it is not a wrong result.

## If you maintain one of these packages

You have the last word on whether an entry is fair. Open an issue or a pull request and the entry is withdrawn or
corrected first and discussed afterwards. We do not open issues in your tracker, we do not use the words
"vulnerability" or "CVE", and we do not publish a wrong result that you do not know about.

## Adding an entry

An entry is a directory `advisories/<package>/KWR-YYYY-NNNN/` with two files:

* `advisory.toml`: what comes out wrong, the exact condition, the effect, how to get the right value on an affected
  release, the upstream report and the upstream fix.
* `cases.py`: the evidence. It has three functions.

  ```python
  def cases():            # (name, trigger, payload); at least three of each kind
  def observed(payload):  # what the package returns, as plain Python data
  def expected(payload):  # the correct value, computed with the standard library only
  ```

  Cases with `trigger=True` meet the condition: every affected release must get them wrong. Cases with
  `trigger=False` are near misses just outside the condition: every release, old and new, must get them right.
  Together they test the condition from both sides. `expected()` may not use the package, NumPy or pandas, and
  nothing may look at a version number.

Check your entry with

```
uv run knownwrong validate
uv run knownwrong measure <package> --ids KWR-YYYY-NNNN --versions <last affected> <first fixed>
```

The condition and the workaround are tested too, on random inputs: write `rule.py` and `example.py` as described in
[docs/testing-conditions.md](docs/testing-conditions.md) and run

```
uv run knownwrong test-rules <package> --ids KWR-YYYY-NNNN
```

`measured.json` and `tested.json` are written by the workflows, never by hand.
