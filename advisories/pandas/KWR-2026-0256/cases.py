"""GroupBy sum/agg('sum')/transform('sum') on timedelta64 adds NaT as its raw int64 sentinel."""


def cases():
    return [
        ("s.sum mixed NaT and valid", True,
         {"target": "series", "method": "sum", "groups": ["a", "a"], "secs": [None, 2], "min_count": 0}),
        ("df.agg('sum') mixed", True,
         {"target": "frame", "method": "agg", "groups": ["a", "a", "b"], "secs": [1, None, 3], "min_count": 0}),
        ("s.transform('sum') mixed", True,
         {"target": "series", "method": "transform", "groups": ["a", "a", "b"], "secs": [None, 5, 4], "min_count": 0}),
        ("s.sum all-NaT group with min_count=0", True,
         {"target": "series", "method": "sum", "groups": ["a", "a", "b"], "secs": [None, None, 4], "min_count": 0}),
        ("s.sum all-NaT group with min_count=1 is unaffected", False,
         {"target": "series", "method": "sum", "groups": ["a", "a", "b"], "secs": [None, None, 4], "min_count": 1}),
        ("df.sum no NaT at all", False,
         {"target": "frame", "method": "sum", "groups": ["a", "a", "b"], "secs": [2, 3, 4], "min_count": 0}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({
        "g": p["groups"],
        "dt": pd.Series([pd.NaT if s is None else pd.Timedelta(seconds=s) for s in p["secs"]], dtype="timedelta64[ns]"),
    })
    gb = df.groupby("g")
    obj = gb["dt"] if p["target"] == "series" else gb
    m = p["method"]
    if m == "sum":
        res = obj.sum(min_count=p.get("min_count", 0))
    elif m == "agg":
        res = obj.agg("sum")
    elif m == "transform":
        res = obj.transform("sum")
    else:
        raise ValueError(m)
    vals = res["dt"].tolist() if p["target"] == "frame" else res.tolist()
    return [None if pd.isna(v) else int(pd.Timedelta(v).value) for v in vals]


def expected(p):
    groups = p["groups"]
    secs = p["secs"]
    min_count = p.get("min_count", 0) if p["method"] == "sum" else 0

    def grp_sum(g):
        present = [s for s, gg in zip(secs, groups) if gg == g and s is not None]
        if len(present) < min_count:
            return None
        return sum(present) * 10**9

    if p["method"] == "transform":
        return [grp_sum(g) for g in groups]
    return [grp_sum(g) for g in sorted(set(groups))]
