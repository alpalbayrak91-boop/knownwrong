"""SeriesGroupBy.transform('nunique') on datetime64/timedelta64 casts counts to timestamps/durations."""


def cases():
    return [
        ("series datetime64[ns] transform('nunique')", True,
         {"target": "series", "dtype": "datetime", "func": "nunique", "callable": False,
          "groups": ["a", "a", "a", "b", "b"], "vals": [1, 1, 2, 3, 4]}),
        ("series tz-aware datetime64 transform('nunique')", True,
         {"target": "series", "dtype": "datetime_utc", "func": "nunique", "callable": False,
          "groups": ["a", "a", "b", "b"], "vals": [1, 2, 3, 3]}),
        ("series timedelta64[ns] transform('nunique')", True,
         {"target": "series", "dtype": "timedelta", "func": "nunique", "callable": False,
          "groups": ["a", "a", "a"], "vals": [1, 1, 3]}),
        ("frame datetime64[ns] transform('nunique') is unaffected", False,
         {"target": "frame", "dtype": "datetime", "func": "nunique", "callable": False,
          "groups": ["a", "a", "a", "b", "b"], "vals": [1, 1, 2, 3, 4]}),
        ("series datetime64[ns] callable nunique is unaffected", False,
         {"target": "series", "dtype": "datetime", "func": "nunique", "callable": True,
          "groups": ["a", "a", "a"], "vals": [1, 1, 2]}),
        ("series int64 transform('nunique') is unaffected", False,
         {"target": "series", "dtype": "int64", "func": "nunique", "callable": False,
          "groups": ["a", "a", "b", "b"], "vals": [1, 1, 2, 3]}),
    ]


def _make_series(vals, dtype):
    import pandas as pd

    if dtype == "datetime":
        base = pd.Timestamp("2020-01-01")
        return pd.Series([base + pd.Timedelta(days=v) for v in vals], dtype="datetime64[ns]")
    if dtype == "datetime_utc":
        base = pd.Timestamp("2020-01-01", tz="UTC")
        return pd.Series([base + pd.Timedelta(days=v) for v in vals])
    if dtype == "timedelta":
        return pd.Series([pd.Timedelta(days=v) for v in vals], dtype="timedelta64[ns]")
    if dtype == "int64":
        return pd.Series(vals, dtype="int64")
    if dtype == "str":
        return pd.Series([f"v{v}" for v in vals], dtype="object")
    raise ValueError(dtype)


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"g": p["groups"], "v": _make_series(p["vals"], p["dtype"])})
    gb = df.groupby("g")
    obj = gb["v"] if p["target"] == "series" else gb
    if p.get("callable", False):
        res = obj.transform(lambda x: getattr(x, p["func"])())
    else:
        res = obj.transform(p["func"])
    col = res["v"] if p["target"] == "frame" else res
    dt = str(col.dtype)
    if dt.startswith("datetime64") or dt.startswith("timedelta64"):
        return [str(x) for x in col.tolist()]
    return [int(x) for x in col.tolist()]


def expected(p):
    groups, vals, func = p["groups"], p["vals"], p["func"]
    out = []
    for g in groups:
        sub = [v for v, gg in zip(vals, groups) if gg == g]
        if func == "nunique":
            out.append(len(set(sub)))
        else:
            out.append(len(sub))
    return out
