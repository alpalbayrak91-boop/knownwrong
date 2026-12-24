import random
from datetime import datetime


def sample(rng: random.Random):
    kind = rng.choice(["month_rev", "month_fwd", "month3", "dst_rev", "dst_fwd", "safe_neg", "safe_none", "safe_diff"])
    closed = rng.choice(["right", "left", "both", "none"])
    container = rng.choice(["lazyframe", "dataframe"])
    engine = "in-memory" if container == "dataframe" else rng.choice(["in-memory", "in-memory", "streaming"])
    dtype = "datetime"
    tz = None
    if kind == "month_rev":
        ts = ["2024-03-01T00:00:00", "2024-03-31T00:00:00", "2024-04-01T00:00:00"]
        if rng.random() < 0.5:
            ts = ["2023-03-01T00:00:00", "2023-03-31T00:00:00", "2023-04-01T00:00:00"]
        period, offset = "28d", "-1mo"
        dtype = rng.choice(["datetime", "date"])
    elif kind == "month_fwd":
        ts = ["2024-02-01T00:00:00", "2024-02-28T00:00:00", "2024-03-01T00:00:00"]
        period, offset = "1mo", "-28d"
        closed = rng.choice(["left", "none"])
        dtype = rng.choice(["datetime", "date"])
    elif kind == "month3":
        ts = ["2024-01-01T00:00:00", "2024-03-25T00:00:00", "2024-04-01T00:00:00"]
        period, offset = "84d", "-3mo"
    elif kind == "dst_rev":
        ts = ["2024-03-31T00:00:00", "2024-04-01T00:00:00", "2024-04-01T01:00:00"]
        period, offset, tz = "24h", "-1d", rng.choice(["Europe/Amsterdam", None])
    elif kind == "dst_fwd":
        ts = ["2024-03-31T00:00:00", "2024-04-01T00:00:00", "2024-04-01T01:00:00"]
        period, offset, tz = "1d", "-24h", rng.choice(["Europe/Amsterdam", None])
    elif kind == "safe_neg":
        ts = ["2024-03-01T00:00:00", "2024-03-31T00:00:00", "2024-04-01T00:00:00"]
        period, offset = "28d", "-28d"
    elif kind == "safe_none":
        ts = ["2024-03-01T00:00:00", "2024-03-31T00:00:00", "2024-04-01T00:00:00"]
        period, offset = "28d", None
    else:
        ts = ["2024-03-01T00:00:00", "2024-03-31T00:00:00", "2024-04-01T00:00:00"]
        period, offset = "30d", "-1mo"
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
    if p.get("engine", "in-memory") != "in-memory":
        return False
    offset = p["offset"]
    period = p["period"]
    if offset is None or offset == "-" + period:
        return False
    pair = (period, offset)
    if pair in (("28d", "-1mo"), ("1mo", "-28d"), ("84d", "-3mo"), ("3mo", "-84d")):
        return True
    if pair in (("24h", "-1d"), ("1d", "-24h")) and p.get("time_zone") is not None:
        return True
    return False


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
