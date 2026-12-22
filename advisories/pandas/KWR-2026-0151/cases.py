"""pandas Series.dt.to_pydatetime() returns a Series on a fresh RangeIndex instead of the parent index."""


def cases():
    return [
        ("int index 10..12", True, {"index": [10, 11, 12]}),
        ("string index", True, {"index": ["a", "b", "c"]}),
        ("non-contiguous index", True, {"index": [5, 2, 9]}),
        ("single element, index 7", True, {"index": [7]}),
        ("labels 0..n-1 but reversed order", True, {"index": [2, 1, 0]}),
        ("default RangeIndex", False, {"index": [0, 1, 2]}),
        ("plain int Index 0..3", False, {"index": [0, 1, 2, 3]}),
        ("single element, label 0", False, {"index": [0]}),
    ]


def observed(p):
    import pandas as pd

    s = pd.Series(
        pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"][: len(p["index"])]),
        index=p["index"],
    )
    out = s.dt.to_pydatetime()
    # Report the labels of the returned Series as plain Python data.
    return [str(i) for i in out.index]


def expected(p):
    # Documented rule: every .dt accessor result keeps the index of the parent Series
    # (s.dt.date, s.dt.normalize, ... all do), and the fix restores that for
    # to_pydatetime as well. So the labels of the result are simply the input labels.
    return [str(i) for i in p["index"]]
