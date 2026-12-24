"""polars rolling() mistakes equal duration estimates for offset == -period."""
import calendar
from datetime import date, datetime, timedelta


def cases():
    month_ts = [
        "2024-03-01T00:00:00",
        "2024-03-31T00:00:00",
        "2024-04-01T00:00:00",
    ]
    month_ts_left = [
        "2024-02-01T00:00:00",
        "2024-02-28T00:00:00",
        "2024-03-01T00:00:00",
    ]
    dst_ts = [
        "2024-03-31T00:00:00",
        "2024-04-01T00:00:00",
        "2024-04-01T01:00:00",
    ]
    # Note: engine="streaming" is intentionally excluded from near misses because
    # older Polars releases (< 1.36.1) also hit this shortcut on streaming.
    return [
        ("leap March, 28d vs -1mo, closed=right", True,
         {"ts": month_ts, "period": "28d", "offset": "-1mo"}),
        ("month-end clamping at leap day", True,
         {"ts": ["2024-01-31T00:00:00", "2024-02-29T00:00:00",
                 "2024-03-31T00:00:00"],
          "period": "28d", "offset": "-1mo"}),
        ("1mo vs -28d, closed=left", True,
         {"ts": month_ts_left, "period": "1mo", "offset": "-28d",
          "closed": "left"}),
        ("DST day vs 24h, Europe/Amsterdam", True,
         {"ts": dst_ts, "period": "24h", "offset": "-1d",
          "time_zone": "Europe/Amsterdam"}),
        ("DataFrame.rolling with Date dtype", True,
         {"ts": month_ts, "period": "28d", "offset": "-1mo",
          "container": "dataframe", "dtype": "date"}),
        ("structural negation -28d is safe", False,
         {"ts": month_ts, "period": "28d", "offset": "-28d"}),
        ("default offset is exactly -period", False,
         {"ts": month_ts, "period": "28d", "offset": None}),
        ("30d vs -1mo has different estimate", False,
         {"ts": month_ts, "period": "30d", "offset": "-1mo"}),
        ("naive 24h vs -1d has no DST shift", False,
         {"ts": dst_ts, "period": "24h", "offset": "-1d"}),
    ]


def _add_months(dt, months):
    serial_month = dt.year * 12 + dt.month - 1 + months
    year, month0 = divmod(serial_month, 12)
    month = month0 + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def _shift_local(dt, duration):
    if duration.endswith("mo"):
        return _add_months(dt, int(duration[:-2]))
    if duration.endswith("d"):
        return dt + timedelta(days=int(duration[:-1]))
    if duration.endswith("h"):
        return dt + timedelta(hours=int(duration[:-1]))
    raise ValueError(duration)


def _fixed_delta(duration):
    if duration.endswith("d"):
        return timedelta(days=int(duration[:-1]))
    if duration.endswith("h"):
        return timedelta(hours=int(duration[:-1]))
    raise ValueError(duration)


def _to_utc(dt, tz):
    if tz is None:
        return dt
    if tz != "Europe/Amsterdam":
        raise ValueError(tz)
    # Amsterdam spring forward 2024-03-31 02:00 -> 03:00 (UTC+1 -> UTC+2).
    after_transition = dt >= datetime(2024, 3, 31, 3, 0)
    return dt - timedelta(hours=2 if after_transition else 1)


def _from_utc(dt, tz):
    if tz is None:
        return dt
    if tz != "Europe/Amsterdam":
        raise ValueError(tz)
    # 2024-03-31 01:00 UTC is the spring-forward instant (02:00 CET -> 03:00 CEST).
    after_transition = dt >= datetime(2024, 3, 31, 1, 0)
    return dt + timedelta(hours=2 if after_transition else 1)


def _in_window(val, lower, upper, closed):
    lo_ok = val >= lower if closed in ("left", "both") else val > lower
    hi_ok = val <= upper if closed in ("right", "both") else val < upper
    return lo_ok and hi_ok


def observed(p):
    import polars as pl

    ts = [datetime.fromisoformat(s) for s in p["ts"]]
    if p.get("dtype") == "date":
        s = pl.Series("t", [t.date() for t in ts])
    else:
        s = pl.Series("t", ts)
        if p.get("time_zone") is not None:
            s = s.dt.replace_time_zone(p["time_zone"])
    kwargs = {
        "index_column": "t",
        "period": p["period"],
        "closed": p.get("closed", "right"),
    }
    if p["offset"] is not None:
        kwargs["offset"] = p["offset"]
    if p.get("container") == "dataframe":
        out = pl.DataFrame({"t": s}).rolling(**kwargs).agg(pl.len())
    else:
        out = pl.LazyFrame({"t": s}).rolling(**kwargs).agg(pl.len()).collect(
            engine=p.get("engine", "in-memory")
        )
    return [int(v) for v in out["len"].to_list()]


def expected(p):
    ts = [datetime.fromisoformat(s) for s in p["ts"]]
    tz = p.get("time_zone") if p.get("dtype") != "date" else None
    closed = p.get("closed", "right")
    offset = p["offset"] if p["offset"] is not None else "-" + p["period"]
    period = p["period"]
    instants = [_to_utc(value, tz) for value in ts]
    counts = []
    for t in ts:
        if offset.endswith("h"):
            lower = _to_utc(t, tz) + _fixed_delta(offset)
            lower_local = _from_utc(lower, tz)
        else:
            lower_local = _shift_local(t, offset)
            lower = _to_utc(lower_local, tz)
        if period.endswith(("mo", "d")):
            upper = _to_utc(_shift_local(lower_local, period), tz)
        else:
            upper = lower + _fixed_delta(period)
        counts.append(sum(1 for v in instants if _in_window(v, lower, upper, closed)))
    return counts
