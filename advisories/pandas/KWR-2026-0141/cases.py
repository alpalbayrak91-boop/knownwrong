"""pandas PeriodIndex - Period scales the result by the frequency multiplier."""


def cases():
    return [
        ("2h, subtract first", True, {"start": "2021-01-01", "n": 3, "freq": "2h", "idx": 0}),
        ("2h, subtract middle", True, {"start": "2021-01-01", "n": 4, "freq": "2h", "idx": 1}),
        ("3D, subtract first", True, {"start": "2021-01-01", "n": 3, "freq": "3D", "idx": 0}),
        ("1h, multiplier one", False, {"start": "2021-01-01", "n": 3, "freq": "1h", "idx": 0}),
        ("1D, multiplier one", False, {"start": "2021-01-01", "n": 4, "freq": "1D", "idx": 1}),
        ("1min, multiplier one", False, {"start": "2021-01-01", "n": 3, "freq": "1min", "idx": 0}),
    ]


def observed(p):
    import pandas as pd
    idx = pd.period_range(start=p["start"], periods=p["n"], freq=p["freq"])
    diff = idx - idx[p["idx"]]
    # Each element is a DateOffset; .n is its magnitude in base units such as
    # hours, days, or minutes.
    return [int(d.n) for d in diff]


def expected(p):
    # Consecutive periods are one freq apart, so element i minus element idx is
    # (i - idx) * freq. DateOffset.n counts base units, hence each step contributes
    # the leading multiplier of freq: 2 hours for "2h" and 3 days for "3D".
    freq = p["freq"]
    end = 0
    while end < len(freq) and freq[end].isdigit():
        end += 1
    multiplier = int(freq[:end])
    return [(i - p["idx"]) * multiplier for i in range(p["n"])]
