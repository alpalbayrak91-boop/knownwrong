import calendar
import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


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
    return dt.replace(tzinfo=ZoneInfo(tz)).astimezone(ZoneInfo("UTC")).replace(tzinfo=None)


def _from_utc(dt, tz):
    if tz is None:
        return dt
    return dt.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(tz)).replace(tzinfo=None)


def _in_window(val, lower, upper, closed):
    lo_ok = val >= lower if closed in ("left", "both") else val > lower
    hi_ok = val <= upper if closed in ("right", "both") else val < upper
    return lo_ok and hi_ok


def _duration_est_hours(duration):
    if duration.endswith("mo"):
        return int(duration[:-2]) * 28 * 24
    if duration.endswith("d"):
        return int(duration[:-1]) * 24
    if duration.endswith("h"):
        return int(duration[:-1])
    return None


def _counts(ts, tz, closed, period, offset, shortcut=False):
    instants = [_to_utc(v, tz) for v in ts]
    out = []
    for t in ts:
        if shortcut:
            if offset.endswith("h"):
                lower = _to_utc(t, tz) + _fixed_delta(offset)
            else:
                lower = _to_utc(_shift_local(t, offset), tz)
            upper = _to_utc(t, tz)
        else:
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
        out.append(sum(1 for v in instants if _in_window(v, lower, upper, closed)))
    return out


def sample(rng: random.Random):
    kind = rng.choice([
        "month1_rev", "month1_fwd", "month2_rev", "month2_fwd",
        "month3_rev", "dst_rev", "dst_fwd", "safe_neg", "safe_none", "safe_diff",
    ])
    closed = rng.choice(["right", "left", "both", "none"])
    container = rng.choice(["lazyframe", "dataframe"])
    engine = rng.choice(["in-memory", "in-memory", "streaming"])
    dtype = "datetime"
    tz = None

    if kind in ("month1_rev", "month1_fwd", "month2_rev", "month2_fwd", "month3_rev", "safe_neg", "safe_none", "safe_diff"):
        year = rng.choice([2023, 2024])
        base = datetime(year, rng.choice([1, 2, 3, 5, 10]), 1)
        span = 110 if "3" in kind else (75 if "2" in kind else 45)
        k_pts = rng.randint(3, 6)
        offsets = sorted(rng.sample(range(span), k_pts))
        ts = [(base + timedelta(days=d)).isoformat() for d in offsets]
        dtype = rng.choice(["datetime", "date"])
        if kind == "month1_rev":
            period, offset = "28d", "-1mo"
        elif kind == "month1_fwd":
            period, offset = "1mo", "-28d"
        elif kind == "month2_rev":
            period, offset = "56d", "-2mo"
        elif kind == "month2_fwd":
            period, offset = "2mo", "-56d"
        elif kind == "month3_rev":
            period, offset = "84d", "-3mo"
        elif kind == "safe_neg":
            period, offset = "28d", "-28d"
        elif kind == "safe_none":
            period, offset = "28d", None
        else:
            period, offset = "30d", "-1mo"
    else:
        base = datetime(2024, 3, 30, 12, 0)
        k_pts = rng.randint(3, 5)
        hours = sorted(rng.sample([h for h in range(72) if (base + timedelta(hours=h)).hour not in (2, 3)], k_pts))
        ts = [(base + timedelta(hours=h)).isoformat() for h in hours]
        tz = rng.choice(["Europe/Amsterdam", None])
        period, offset = ("24h", "-1d") if kind == "dst_rev" else ("1d", "-24h")

    return {
        "ts": ts,
        "period": period,
        "offset": offset,
        "closed": closed,
        "container": container,
        "engine": engine,
        "dtype": dtype,
        "time_zone": tz,
    }


def applies(p):
    if p.get("container", "lazyframe") == "lazyframe" and p.get("engine", "in-memory") != "in-memory":
        return False
    offset = p["offset"]
    period = p["period"]
    if offset is None or offset == "-" + period:
        return False
    est_off = _duration_est_hours(offset)
    est_per = _duration_est_hours(period)
    if est_off is None or est_per is None or est_off >= 0 or -est_off != est_per:
        return False
    ts = [datetime.fromisoformat(s) for s in p["ts"]]
    tz = p.get("time_zone") if p.get("dtype") != "date" else None
    closed = p.get("closed", "right")
    return _counts(ts, tz, closed, period, offset, shortcut=False) != _counts(
        ts, tz, closed, period, offset, shortcut=True
    )


def workaround(p):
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
    out = pl.LazyFrame({"t": s}).rolling(**kwargs).agg(pl.len()).collect(engine="streaming")
    return [int(v) for v in out["len"].to_list()]
