"""In-memory polars rolling mistakes equal duration estimates for offset == -period."""
import calendar
from datetime import datetime, timedelta


def cases():
    month_ts = [
        "2024-03-01T00:00:00",
        "2024-03-31T00:00:00",
        "2024-04-01T00:00:00",
    ]
    dst_ts = [
        "2024-03-31T00:00:00",
        "2024-04-01T00:00:00",
        "2024-04-01T01:00:00",
    ]
    return [
        ("leap March, calendar month versus 28 days", True,
         {"ts": month_ts, "period": "28d", "offset": "-1mo"}),
        ("month-end clamping at leap day", True,
         {"ts": ["2024-01-31T00:00:00", "2024-02-29T00:00:00",
                 "2024-03-31T00:00:00"],
          "period": "28d", "offset": "-1mo"}),
        ("non-leap February", True,
         {"ts": ["2023-03-01T00:00:00", "2023-03-31T00:00:00",
                 "2023-04-01T00:00:00"],
          "period": "28d", "offset": "-1mo"}),
        ("DST day versus 24 hours, Europe/Amsterdam", True,
         {"ts": dst_ts, "period": "24h", "offset": "-1d",
          "time_zone": "Europe/Amsterdam"}),
        ("structural negation -28d is safe", False,
         {"ts": month_ts, "period": "28d", "offset": "-28d"}),
        ("default offset is exactly -period", False,
         {"ts": month_ts, "period": "28d", "offset": None}),
        ("streaming engine uses calendar bounds", False,
         {"ts": month_ts, "period": "28d", "offset": "-1mo",
          "engine": "streaming"}),
        ("DST day versus 24 hours, streaming engine", False,
         {"ts": dst_ts, "period": "24h", "offset": "-1d",
          "time_zone": "Europe/Amsterdam", "engine": "streaming"}),
    ]


def _add_months(dt, months):
    # Calendar arithmetic clamps the day at the end of a shorter target month.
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
    # Amsterdam clocks jumped from 02:00 to 03:00 on 2024-03-31. For the
    # unambiguous local times used here, the offset is UTC+1 before that
    # transition and UTC+2 from 03:00 onward.
    after_transition = dt >= datetime(2024, 3, 31, 3, 0)
    return dt - timedelta(hours=2 if after_transition else 1)


def observed(p):
    import polars as pl

    lf = pl.LazyFrame({"t": [datetime.fromisoformat(s) for s in p["ts"]]})
    if p.get("time_zone") is not None:
        lf = lf.with_columns(pl.col("t").dt.replace_time_zone(p["time_zone"]))
    kwargs = {"index_column": "t", "period": p["period"]}
    if p["offset"] is not None:
        kwargs["offset"] = p["offset"]
    out = lf.rolling(**kwargs).agg(pl.len()).collect(
        engine=p.get("engine", "in-memory")
    )
    return [int(v) for v in out["len"].to_list()]


def expected(p):
    # Polars documents the right-closed window at t as
    # "(t + offset, t + offset + period]". Apply calendar offsets in local
    # time, then add the fixed day/hour period as elapsed time. Thus 24 hours
    # after 2024-03-31 00:00 in Amsterdam is 2024-04-01 01:00 local time.
    ts = [datetime.fromisoformat(s) for s in p["ts"]]
    tz = p.get("time_zone")
    offset = p["offset"] if p["offset"] is not None else "-" + p["period"]
    instants = [_to_utc(value, tz) for value in ts]
    counts = []
    for t in ts:
        lower = _to_utc(_shift_local(t, offset), tz)
        upper = lower + _fixed_delta(p["period"])
        counts.append(sum(1 for value in instants if lower < value <= upper))
    return counts
