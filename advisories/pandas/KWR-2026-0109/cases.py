"""pandas GroupBy.transform('mean') averages the NaT sentinel into timedelta groups."""


def cases():
    return [
        ("single group with NaT", True, {"values": ["1 day", "3 days", None], "groups": [1, 1, 1]}),
        ("two groups, one mixed", True, {"values": ["2 days", "4 days", None, "6 days"], "groups": [1, 1, 1, 2]}),
        ("NaT first in group", True, {"values": [None, "10 days", "20 days"], "groups": [1, 1, 1]}),
        ("no NaT", False, {"values": ["1 day", "3 days", "5 days"], "groups": [1, 1, 1]}),
        ("no NaT, two groups", False, {"values": ["2 days", "4 days", "6 days"], "groups": [1, 1, 2]}),
        ("NaT alone in its own group", False, {"values": ["1 day", "3 days", None], "groups": [1, 1, 2]}),
    ]


def observed(p):
    import pandas as pd
    s = pd.Series(p["values"], dtype="timedelta64[ns]")
    # numeric_only=False admits timedelta data on older releases whose default
    # fast path otherwise raises DataError; the tested operation is unchanged.
    out = s.groupby(p["groups"]).transform("mean", numeric_only=False)
    # Box each result as a pandas Timedelta and report integer nanoseconds.
    # Represent NaT as None so missing and numeric results compare directly.
    return [None if pd.isna(v) else int(pd.Timedelta(v).value) for v in out]


def expected(p):
    # GroupBy.mean is documented as "Compute mean of groups, excluding missing
    # values." NaT is the missing value for timedelta data, so each group mean
    # uses only its valid timedeltas. A group containing only NaT stays NaT.
    day = 24 * 3600 * 10 ** 9
    vals = [None if v is None else int(v.split()[0]) * day for v in p["values"]]
    result = []
    for g in p["groups"]:
        present = [v for v, gg in zip(vals, p["groups"]) if gg == g and v is not None]
        # All chosen means are whole numbers of nanoseconds.
        result.append(None if not present else sum(present) // len(present))
    return result
