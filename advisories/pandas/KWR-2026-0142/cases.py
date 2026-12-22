"""pandas Series.isin() on uint64 columns matches values that differ only in the low bits.

Before the fix, a Python list of ints passed to isin() was inferred as int64 and the
comparison was upcast to float64, so a uint64 value and a distinct candidate that round
to the same float64 were treated as equal. This starts at 2**53, where float64 spacing
is 2, and is worse for larger integers.
"""


def cases():
    big = 1378774140726870442
    return [
        ("single value, candidate differs in low bits", True,
         {"values": [big], "candidates": [1378774140726870528]}),
        ("single value, candidate differs by 80", True,
         {"values": [big], "candidates": [1378774140726870522]}),
        ("two values, candidate rounds onto the first", True,
         {"values": [big, 2 ** 63 + 1], "candidates": [1378774140726870528]}),
        ("at 2**53, candidate 2**53+1 rounds onto the value", True,
         {"values": [2 ** 53], "candidates": [2 ** 53 + 1]}),
        ("candidate equals the value exactly", False,
         {"values": [big], "candidates": [big]}),
        ("candidate far away", False,
         {"values": [big], "candidates": [big + 10 ** 9]}),
        ("small uint64 values are exact in float64", False,
         {"values": [1, 2, 3], "candidates": [2, 4]}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd
    s = pd.Series(p["values"], dtype=np.uint64)
    return [bool(x) for x in s.isin(p["candidates"]).tolist()]


def expected(p):
    # isin() is a membership test: element i is True iff values[i] appears in candidates.
    # Plain integer equality is exact, so no rounding can occur.
    return [v in p["candidates"] for v in p["values"]]
