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
    out = s.groupby(p["groups"]).transform("mean")
    # report each row in nanoseconds as an int so the comparison is exact
    return [int(v) for v in out.astype("int64").tolist()]


def expected(p):
    # pandas' documented rule: NaT is a missing value and is skipped by mean(),
    # so the group mean is the mean of the non-missing timedeltas in that group.
    # A group whose only value is NaT has no mean and stays NaT.
    day = 24 * 3600 * 10 ** 9
    vals = [None if v is None else int(v.split()[0]) * day for v in p["values"]]
    result = []
    for g in p["groups"]:
        present = [v for v, gg in zip(vals, p["groups"]) if gg == g and v is not None]
        result.append(None if not present else sum(present) // len(present))
    return result


def same(a, b):
    # NaT is represented as None in expected(); compare elementwise
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if y is None:
            if x != -(2 ** 63):
                return False
        elif x != y:
            return False
    return True
