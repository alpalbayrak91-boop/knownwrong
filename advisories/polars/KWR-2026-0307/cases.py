"""dt.date() and dt.truncate() retain stale sorted flags when values step backward."""
from datetime import date, datetime, timedelta

CASEY_CHANGE = datetime(2010, 3, 4, 15, 0, 0)


def cases():
    return [
        ("dt.date across Casey backward transition", True,
         {"mode": "tz_date", "tz": "Antarctica/Casey", "start": "2010-03-04T13:00:00", "n": 4, "desc": False, "api": "Series"}),
        ("dt.truncate 1d across Casey transition", True,
         {"mode": "tz_truncate", "tz": "Antarctica/Casey", "start": "2010-03-04T13:00:00", "n": 4, "desc": True, "api": "Expr"}),
        ("dt.truncate per-row naive Datetime", True,
         {"mode": "per_row_dt", "vals": ["2020-01-01T10:30:00", "2020-01-01T10:45:00"], "everys": ["1m", "1d"], "desc": False, "api": "Series"}),
        ("dt.truncate per-row Date", True,
         {"mode": "per_row_date", "vals": ["2020-01-15", "2020-01-16"], "everys": ["1d", "1mo"], "desc": False, "api": "Series"}),
        ("dt.date UTC monotonic", False,
         {"mode": "tz_date", "tz": "UTC", "start": "2010-03-04T13:00:00", "n": 4, "desc": False, "api": "Series"}),
        ("dt.truncate per-row monotonic Date", False,
         {"mode": "per_row_date", "vals": ["2020-01-15", "2020-02-16"], "everys": ["1mo", "1d"], "desc": False, "api": "Series"}),
    ]


def _build_out(p):
    import polars as pl

    mode = p["mode"]
    if mode in ("tz_date", "tz_truncate"):
        start = datetime.fromisoformat(p["start"])
        vals = [start + timedelta(hours=i) for i in range(p["n"])]
        s = (
            pl.Series("t", vals, dtype=pl.Datetime("us"))
            .dt.replace_time_zone("UTC")
            .sort(descending=p["desc"])
            .dt.convert_time_zone(p["tz"])
        )
        if p["api"] == "Expr":
            expr = pl.col("t").dt.date() if mode == "tz_date" else pl.col("t").dt.truncate("1d")
            return pl.DataFrame({"t": s}).select(expr)["t"]
        return s.dt.date() if mode == "tz_date" else s.dt.truncate("1d")
    if mode == "per_row_dt":
        vals = [datetime.fromisoformat(v) for v in p["vals"]]
        s = pl.Series("t", vals, dtype=pl.Datetime("us")).sort(descending=p["desc"])
    else:
        vals = [date.fromisoformat(v) for v in p["vals"]]
        s = pl.Series("t", vals, dtype=pl.Date).sort(descending=p["desc"])
    ev = pl.Series("e", p["everys"])
    if p["api"] == "Expr":
        return pl.DataFrame({"t": s, "e": ev}).select(pl.col("t").dt.truncate(pl.col("e")))["t"]
    return s.dt.truncate(ev)


def _fmt(v):
    if isinstance(v, datetime) and v.tzinfo is not None:
        return v.replace(tzinfo=None).isoformat()
    return v.isoformat()


def observed(p):
    out = _build_out(p)
    return [_fmt(out.min())] + [_fmt(v) for v in out.sort().to_list()]


def _trunc_dt(dt, every):
    if every == "1m":
        return dt.replace(second=0, microsecond=0)
    if every == "1h":
        return dt.replace(minute=0, second=0, microsecond=0)
    if every == "1d":
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if every == "1mo":
        return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    raise ValueError(every)


def _trunc_date(d, every):
    if every == "1d":
        return d
    if every == "1mo":
        return d.replace(day=1)
    raise ValueError(every)


def _expected_seq(p):
    mode = p["mode"]
    if mode in ("tz_date", "tz_truncate"):
        start = datetime.fromisoformat(p["start"])
        utcs = [start + timedelta(hours=i) for i in range(p["n"])]
        if p["desc"]:
            utcs = list(reversed(utcs))
        seq = []
        for utc in utcs:
            if p["tz"] == "Antarctica/Casey":
                off = 480 if utc >= CASEY_CHANGE else 660
            else:
                off = 0
            local_d = (utc + timedelta(minutes=off)).date()
            if mode == "tz_date":
                seq.append(local_d)
            else:
                seq.append(datetime(local_d.year, local_d.month, local_d.day))
        return seq
    if mode == "per_row_dt":
        vals = sorted([datetime.fromisoformat(v) for v in p["vals"]], reverse=p["desc"])
        return [_trunc_dt(v, e) for v, e in zip(vals, p["everys"])]
    vals = sorted([date.fromisoformat(v) for v in p["vals"]], reverse=p["desc"])
    return [_trunc_date(v, e) for v, e in zip(vals, p["everys"])]


def expected(p):
    seq = _expected_seq(p)
    return [_fmt(min(seq))] + [_fmt(v) for v in sorted(seq)]
