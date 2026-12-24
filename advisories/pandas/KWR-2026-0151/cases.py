"""pandas Series.dt.to_pydatetime() drops both the parent index and name."""


def cases():
    return [
        ("int index 10..12", True, {"index": [10, 11, 12], "name": None}),
        ("string index", True, {"index": ["a", "b", "c"], "name": None}),
        ("non-contiguous index", True, {"index": [5, 2, 9], "name": None}),
        ("single element, index 7", True, {"index": [7], "name": None}),
        ("labels 0..n-1 but reversed order", True, {"index": [2, 1, 0], "name": None}),
        ("default RangeIndex with name", True, {"index": [0, 1, 2], "name": "dates"}),
        ("empty Series with name", True, {"index": [], "name": "dates"}),
        ("default RangeIndex, no name", False, {"index": [0, 1, 2], "name": None}),
        ("plain int Index 0..3, no name", False, {"index": [0, 1, 2, 3], "name": None}),
        ("single element, label 0, no name", False, {"index": [0], "name": None}),
        ("empty Series, no name", False, {"index": [], "name": None}),
    ]


def observed(p):
    import pandas as pd

    dates = pd.date_range(p.get("start_date", "2026-01-01"), periods=len(p["index"]), freq="MS")
    s = pd.Series(dates, index=p["index"], name=p.get("name"))
    if p.get("tz"):
        s = s.dt.tz_localize(p["tz"])
    if p.get("dtype"):
        s = s.astype(p["dtype"])
    out = s.dt.to_pydatetime()
    return {"index": [str(i) for i in out.index], "name": out.name}


def expected(p):
    return {"index": [str(i) for i in p["index"]], "name": p.get("name")}
