"""Stale sorted flags in polars corrupt aggregates after temporal operations insert interior or two-sided nulls."""
from datetime import date, datetime, timedelta, timezone

EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
EPOCH_DT = datetime(1970, 1, 1)
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1


def cases():
    return [
        ("tz gap middle asc", True,
         {"kind": "tz", "slots": [0, 1, 2, 3, 4, 5], "desc": False}),
        ("tz gap middle desc", True,
         {"kind": "tz", "slots": [0, 1, 2, 3, 4, 5], "desc": True}),
        ("date->ns both ends oob", True,
         {"kind": "date_ns", "values": ["0001-01-01", "1969-12-31", "2000-05-05", "9999-12-31"], "desc": False}),
        ("dt(us)->ns both ends oob", True,
         {"kind": "dt_ns", "unit": "us", "values": ["0001-01-01T00:00:00", "1969-12-31T00:00:00", "2000-05-05T00:00:00", "9999-12-31T00:00:00"], "desc": False}),
        ("dt(ms)->date both ends oob", True,
         {"kind": "dt_date", "ms": [-(1 << 62), -86400000, 0, 1 << 62], "desc": False}),
        ("tz gap only at start", False,
         {"kind": "tz", "slots": [2, 3, 4, 5], "desc": False}),
        ("date->ns only end oob", False,
         {"kind": "date_ns", "values": ["1969-12-31", "2000-05-05", "9999-12-31"], "desc": False}),
        ("dt(us)->ns in range", False,
         {"kind": "dt_ns", "unit": "us", "values": ["1969-12-31T00:00:00", "2000-05-05T00:00:00"], "desc": False}),
    ]


def _iso(v):
    return None if v is None else v.isoformat()


def _build(p):
    import polars as pl

    kind = p["kind"]
    if kind == "tz":
        vals = [datetime(2021, 3, 14, 1) + timedelta(minutes=30 * i) for i in p["slots"]]
        s = pl.Series("t", vals, dtype=pl.Datetime("us")).sort(descending=p["desc"])
        return s.dt.replace_time_zone("America/New_York", non_existent="null")
    if kind == "date_ns":
        vals = [date.fromisoformat(v) for v in p["values"]]
        s = pl.Series("t", vals, dtype=pl.Date).sort(descending=p["desc"])
        return s.cast(pl.Datetime("ns"), strict=False)
    if kind == "dt_ns":
        vals = [datetime.fromisoformat(v) for v in p["values"]]
        s = pl.Series("t", vals, dtype=pl.Datetime(p["unit"])).sort(descending=p["desc"])
        return s.cast(pl.Datetime("ns"), strict=False)
    s = pl.Series("t", p["ms"], dtype=pl.Int64).cast(pl.Datetime("ms")).sort(descending=p["desc"])
    return s.cast(pl.Date, strict=False)


def _summarize(s):
    import polars as pl

    df = pl.DataFrame({"t": s}).group_by("t").len().sort("t")
    rows = sorted(
        [(_iso(v), int(c)) for v, c in df.rows()],
        key=lambda r: (r[0] is not None, r[0] or ""),
    )
    return [_iso(s.min()), _iso(s.max()), int(s.n_unique()), rows]


def observed(p):
    return _summarize(_build(p))


def _expected_vals(p):
    kind = p["kind"]
    if kind == "tz":
        slots = sorted(p["slots"], reverse=p["desc"])
        vals = []
        for i in slots:
            wall = datetime(2021, 3, 14, 1) + timedelta(minutes=30 * i)
            if wall.hour == 2:
                vals.append(None)
            else:
                off = timezone(timedelta(hours=-5 if wall.hour < 2 else -4))
                vals.append(wall.replace(tzinfo=off))
        return vals
    if kind == "date_ns":
        ds = sorted([date.fromisoformat(v) for v in p["values"]], reverse=p["desc"])
        vals = []
        for d in ds:
            ns = (d.toordinal() - EPOCH_ORDINAL) * 86400 * 10**9
            vals.append(datetime(d.year, d.month, d.day) if I64_MIN <= ns <= I64_MAX else None)
        return vals
    if kind == "dt_ns":
        dts = sorted([datetime.fromisoformat(v) for v in p["values"]], reverse=p["desc"])
        vals = []
        for dt in dts:
            delta = dt - EPOCH_DT
            ns = (delta.days * 86400 + delta.seconds) * 10**9
            vals.append(dt if I64_MIN <= ns <= I64_MAX else None)
        return vals
    ms_list = sorted(p["ms"], reverse=p["desc"])
    vals = []
    for m in ms_list:
        days = m // 86400000
        if I32_MIN <= days <= I32_MAX:
            vals.append(date.fromordinal(EPOCH_ORDINAL + days))
        else:
            vals.append(None)
    return vals


def expected(p):
    vals = _expected_vals(p)
    present = [v for v in vals if v is not None]
    lo = _iso(min(present)) if present else None
    hi = _iso(max(present)) if present else None
    n_uniq = len(set(vals))
    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    rows = sorted(
        [(_iso(k), c) for k, c in counts.items()],
        key=lambda r: (r[0] is not None, r[0] or ""),
    )
    return [lo, hi, n_uniq, rows]
