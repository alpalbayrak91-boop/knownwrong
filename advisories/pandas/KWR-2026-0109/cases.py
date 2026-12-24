"""GroupBy mean / agg('mean') / transform('mean') averages the NaT sentinel on datetime64 and timedelta64."""


def cases():
    return [
        ("timedelta transform('mean'), mixed group", True,
         {"target": "series", "method": "transform", "dtype": "timedelta", "groups": [1, 1, 1], "days": [1, 3, None]}),
        ("datetime mean(), two groups one mixed", True,
         {"target": "frame", "method": "mean", "dtype": "datetime", "groups": [1, 1, 1, 2], "days": [2, 4, None, 6]}),
        ("tz-aware datetime agg('mean'), NaT first", True,
         {"target": "series", "method": "agg", "dtype": "datetime_utc", "groups": [1, 1, 1], "days": [None, 10, 20]}),
        ("timedelta mean(), no NaT", False,
         {"target": "series", "method": "mean", "dtype": "timedelta", "groups": [1, 1, 1], "days": [1, 3, 5]}),
        ("datetime transform('mean'), all-NaT group", False,
         {"target": "frame", "method": "transform", "dtype": "datetime", "groups": [1, 1, 2, 2], "days": [2, 4, None, None]}),
        ("timedelta transform(callable), mixed group", False,
         {"target": "series", "method": "transform_callable", "dtype": "timedelta", "groups": [1, 1, 1], "days": [1, 3, None]}),
    ]


def _make_series(days, dtype):
    import pandas as pd

    if dtype == "timedelta":
        return pd.Series([pd.NaT if d is None else pd.Timedelta(days=d) for d in days], dtype="timedelta64[ns]")
    if dtype == "datetime":
        base = pd.Timestamp("2020-01-01")
        return pd.Series([pd.NaT if d is None else base + pd.Timedelta(days=d) for d in days], dtype="datetime64[ns]")
    if dtype == "datetime_utc":
        base = pd.Timestamp("2020-01-01", tz="UTC")
        return pd.Series([pd.NaT if d is None else base + pd.Timedelta(days=d) for d in days])
    raise ValueError(dtype)


def _to_ns(res, target, dtype):
    import pandas as pd

    vals = res["x"].tolist() if target == "frame" else res.tolist()
    out = []
    for v in vals:
        if pd.isna(v):
            out.append(None)
        elif dtype == "timedelta":
            out.append(int(pd.Timedelta(v).value))
        else:
            out.append(int(pd.Timestamp(v).value))
    return out


def observed(p):
    import pandas as pd

    s = _make_series(p["days"], p["dtype"])
    df = pd.DataFrame({"g": p["groups"], "x": s})
    gb = df.groupby("g")
    obj = gb["x"] if p["target"] == "series" else gb
    m = p["method"]
    if m == "mean":
        res = obj.mean(numeric_only=False)
    elif m == "agg":
        res = obj.agg("mean", numeric_only=False) if p["target"] == "series" else obj.agg("mean")
    elif m == "transform":
        res = obj.transform("mean", numeric_only=False) if p["target"] == "series" else obj.transform("mean")
    elif m == "transform_callable":
        res = obj.transform(pd.Series.mean)
    else:
        raise ValueError(m)
    return _to_ns(res, p["target"], p["dtype"])


def expected(p):
    from datetime import datetime, timezone

    day_ns = 24 * 3600 * 10 ** 9
    base_ns = 0 if p["dtype"] == "timedelta" else int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()) * 10 ** 9
    vals = [None if d is None else base_ns + d * day_ns for d in p["days"]]
    groups = p["groups"]

    def group_mean(g):
        present = [v for v, gg in zip(vals, groups) if gg == g and v is not None]
        return None if not present else sum(present) // len(present)

    if p["method"] in ("transform", "transform_callable"):
        return [group_mean(g) for g in groups]
    return [group_mean(g) for g in sorted(set(groups))]


def same(got, want):
    if len(got) != len(want):
        return False
    for a, b in zip(got, want):
        if (a is None) != (b is None):
            return False
        if a is not None and abs(a - b) > 1000:
            return False
    return True
