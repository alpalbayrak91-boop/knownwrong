# Conditions and workarounds are tested, not just written

Reviews of this database found the same weakness again and again: the test cases were fine, the prose was not. Conditions
were fitted to the example in the upstream report, workarounds crashed on real data, functions were missing. So the
condition and the workaround of an entry are now code, and they are run on hundreds of random inputs, on the last affected
and on the first fixed release.

Besides `advisory.toml` and `cases.py` (see [CONTRIBUTING.md](../CONTRIBUTING.md)) an entry has

* `rule.py`
  * `sample(rng)` draws a random payload for `observed()` and `expected()`, inside and outside the condition. It varies
    every option, dtype, size and function that the condition covers or could be confused with.
  * `applies(payload)` is the documented condition, as short code that looks at the input only. Standard library only. It is
    something that a user can check, not a simulation of the bug.
  * `workaround(payload)` does what the documented workaround says and returns the result in the same form as `observed()`.
* `example.py`: at most a dozen lines as a user would write them, which print the wrong value on the affected release.

`uv run knownwrong test-rules PACKAGE --ids ID` runs all of it and lists what is wrong. An entry passes when

1. every input that meets the condition gives a wrong value (a few may be right by coincidence, at most 5 percent),
2. no input that does not meet the condition gives a wrong value,
3. every input is right on the fixed release (or raises, if the fix was to raise),
4. no wrong value comes with a warning,
5. the workaround is right whenever the condition holds,
6. the example prints different things on the two releases, and `knownwrong check` finds the defect in it.

## How to find the true extent

Read the source of the fix, not only the report: which functions, dtypes and options go through the changed lines? Then ask
both releases. Write a file with

```python
def variants():
    return [("Series.rank(), Float64, nothing missing", lambda: ...), ...]     # each returns plain Python data
```

and run `uv run knownwrong probe ID variants.py`. It calls every variant on both releases and marks those that differ. Vary
one thing at a time from a failing call: every option that the condition names or silently assumes, other dtypes and
containers, missing values, sizes 0, 1 and 2, the sibling functions, both sides of every threshold, and the plainest calls
people make.

What `sample()` never varies is not tested. If the condition says "for any method", `sample()` has to draw the method. If there
is a part of the condition that it does not cover, say so in `limits`, one sentence that is shown on the page of the entry.

Some results are right by coincidence so often that rule 1 cannot hold, for example when a wrong weight moves a median only half
of the time. Do not shrink `sample()` to get rid of them. Explain it in `right_by_chance`; then 10 percent wrong is enough. The same field says when some of those
calls raise an error instead.

If `cases.py` compares with its own `same()`, keep the tolerance as tight as the correct releases allow and say why in a comment.

## An example

KWR-2026-0299 used to say: "with method='min', use a nullable Float32 or Float64 Series containing the distinct values
-9.791984e-21, 9.3715776e-26 and 1.8790257e-28, one missing entry, and 5.4954145e29". That is the example of the report. Two
reviewers called it too narrow, and nobody noticed what matters. The probe showed that all methods except `first` are
affected, and that on the tested release *nothing* is wrong unless a value is missing. The entry now says: at least one missing
value, two different values 1e-13 or less apart, any method but `first`. In 400 random calls, all 354 outside that condition were right
and 44 of the 46 inside it were wrong; the other two sit on the threshold.

Then the evidence ran on all releases, and one near miss, "nothing missing", was wrong on pandas 1.3 and 1.4: those releases do
not even need the missing value. The rule is tested on two releases only, so look at `measured.json` too. A near miss that fails
on older releases belongs in the text ("from pandas 1.5 on ...") and not among the near misses.
