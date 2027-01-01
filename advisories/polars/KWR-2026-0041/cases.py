"""polars: temporal cast to a finer unit silently wraps around on i64 overflow."""
from datetime import date, datetime

EPOCH_DATE = date(1970, 1, 1)
EPOCH_DT = datetime(1970, 1, 1)
I64_MIN = -(2 ** 63)
I64_MAX = 2 ** 63 - 1
UNIT_SCALE = {"ms": 10 ** 3, "us": 10 ** 6, "ns": 10 ** 9}


def cases():
    return [
        ("date below ns", True,
         {"kind": "date", "vals": [[1677, 9, 21]], "from_unit": None, "to_unit": "ns", "api": "Series"}),
        ("date above ns via Expr", True,
         {"kind": "date", "vals": [[2262, 4, 12]], "from_unit": None, "to_unit": "ns", "api": "Expr"}),
        ("datetime us->ns overflow", True,
         {"kind": "datetime", "vals": [[9999, 1, 1, 0, 0, 0]], "from_unit": "us", "to_unit": "ns", "api": "Series"}),
        ("duration ms->us overflow", True,
         {"kind": "duration", "vals": [10 ** 16], "from_unit": "ms", "to_unit": "us", "api": "Expr"}),
        ("date overflow via DataFrame.cast", True,
         {"kind": "date", "vals": [[1677, 9, 21]], "from_unit": None, "to_unit": "ns", "api": "DataFrame"}),
        ("datetime overflow via LazyFrame.cast", True,
         {"kind": "datetime", "vals": [[9999, 1, 1, 0, 0, 0]], "from_unit": "us", "to_unit": "ns", "api": "LazyFrame"}),
        ("date lower ns limit", False,
         {"kind": "date", "vals": [[1677, 9, 22]], "from_unit": None, "to_unit": "ns", "api": "Series"}),
        ("date to us fits", False,
         {"kind": "date", "vals": [[1677, 9, 21]], "from_unit": None, "to_unit": "us", "api": "Series"}),
        ("duration downscale ns->us", False,
         {"kind": "duration", "vals": [10 ** 18], "from_unit": "ns", "to_unit": "us", "api": "Series"}),
    ]


def _make_series(p):
    import polars as pl

    kind = p["kind"]
    if kind == "date":
        vals = [None if v is None else date(*v) for v in p["vals"]]
        return pl.Series("x", vals, dtype=pl.Date), pl.Datetime(p["to_unit"])
    if kind == "datetime":
        vals = [None if v is None else datetime(*v) for v in p["vals"]]
        return pl.Series("x", vals, dtype=pl.Datetime(p["from_unit"])), pl.Datetime(p["to_unit"])
    return pl.Series("x", p["vals"], dtype=pl.Int64).cast(pl.Duration(p["from_unit"])), pl.Duration(p["to_unit"])


def observed(p):
    import polars as pl

    s, to_dt = _make_series(p)
    if p["api"] == "Expr":
        out = pl.DataFrame({"x": s}).select(pl.col("x").cast(to_dt, strict=False))["x"]
    elif p["api"] == "DataFrame":
        out = pl.DataFrame({"x": s}).cast(to_dt, strict=False)["x"]
    elif p["api"] == "LazyFrame":
        out = pl.DataFrame({"x": s}).lazy().cast(to_dt, strict=False).collect()["x"]
    else:
        out = s.cast(to_dt, strict=False)
    if p["kind"] == "duration":
        return out.cast(pl.Int64).to_list()
    return [None if v is None else v.isoformat() for v in out.to_list()]


def _to_ticks(kind, v, from_unit, to_unit):
    if kind == "date":
        d = date(*v)
        ticks = (d - EPOCH_DATE).days * 86400 * UNIT_SCALE[to_unit]
        return ticks, datetime(d.year, d.month, d.day).isoformat()
    if kind == "datetime":
        dt = datetime(*v)
        delta = dt - EPOCH_DT
        from_scale = UNIT_SCALE[from_unit]
        to_scale = UNIT_SCALE[to_unit]
        src_ticks = (delta.days * 86400 + delta.seconds) * from_scale + (delta.microseconds * from_scale // 10 ** 6)
        if to_scale >= from_scale:
            ticks = src_ticks * (to_scale // from_scale)
        else:
            ticks = int(src_ticks / (from_scale // to_scale))
        return ticks, dt.isoformat()
    from_scale = UNIT_SCALE[from_unit]
    to_scale = UNIT_SCALE[to_unit]
    if to_scale >= from_scale:
        ticks = v * (to_scale // from_scale)
    else:
        ratio = from_scale // to_scale
        ticks = int(v / ratio) if v >= 0 else -((-v) // ratio)
    return ticks, ticks


def expected(p):
    out = []
    for v in p["vals"]:
        if v is None:
            out.append(None)
            continue
        ticks, rendered = _to_ticks(p["kind"], v, p["from_unit"], p["to_unit"])
        if not (I64_MIN <= ticks <= I64_MAX):
            out.append(None)
        else:
            out.append(rendered)
    return out
