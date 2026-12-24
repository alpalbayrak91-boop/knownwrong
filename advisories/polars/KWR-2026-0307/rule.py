from datetime import date, datetime, timedelta
import random

CASEY_CHANGE = datetime(2010, 3, 4, 15, 0, 0)


def sample(rng: random.Random):
    mode = rng.choice(["tz_date", "tz_truncate", "per_row_dt", "per_row_date"])
    desc = rng.choice([False, True])
    api = rng.choice(["Series", "Expr"])

    if mode in ("tz_date", "tz_truncate"):
        tz = rng.choice(["Antarctica/Casey", "Antarctica/Casey", "UTC"])
        start_h = rng.randint(10, 16)
        n = rng.randint(2, 5)
        start = datetime(2010, 3, 4, start_h, 0, 0).isoformat()
        return {"mode": mode, "tz": tz, "start": start, "n": n, "desc": desc, "api": api}
    if mode == "per_row_dt":
        n = rng.randint(2, 4)
        base = datetime(2020, 1, 1, 0, 0, 0)
        vals = sorted(
            [(base + timedelta(hours=rng.randint(0, 72), minutes=rng.randint(0, 59))).isoformat() for _ in range(n)]
        )
        everys = [rng.choice(["1m", "1h", "1d"]) for _ in range(n)]
        return {"mode": mode, "vals": vals, "everys": everys, "desc": desc, "api": api}
    n = rng.randint(2, 4)
    base = date(2020, 1, 1)
    vals = sorted([(base + timedelta(days=rng.randint(0, 60))).isoformat() for _ in range(n)])
    everys = [rng.choice(["1d", "1mo"]) for _ in range(n)]
    return {"mode": mode, "vals": vals, "everys": everys, "desc": desc, "api": api}


def _trunc_dt(dt, every):
    if every == "1m":
        return dt.replace(second=0, microsecond=0)
    if every == "1h":
        return dt.replace(minute=0, second=0, microsecond=0)
    if every == "1d":
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _trunc_date(d, every):
    return d if every == "1d" else d.replace(day=1)


def _seq(p):
    mode = p["mode"]
    if mode in ("tz_date", "tz_truncate"):
        start = datetime.fromisoformat(p["start"])
        utcs = [start + timedelta(hours=i) for i in range(p["n"])]
        if p["desc"]:
            utcs = list(reversed(utcs))
        seq = []
        for utc in utcs:
            off = (480 if utc >= CASEY_CHANGE else 660) if p["tz"] == "Antarctica/Casey" else 0
            local_d = (utc + timedelta(minutes=off)).date()
            seq.append(local_d if mode == "tz_date" else datetime(local_d.year, local_d.month, local_d.day))
        return seq
    if mode == "per_row_dt":
        vals = sorted([datetime.fromisoformat(v) for v in p["vals"]], reverse=p["desc"])
        return [_trunc_dt(v, e) for v, e in zip(vals, p["everys"])]
    vals = sorted([date.fromisoformat(v) for v in p["vals"]], reverse=p["desc"])
    return [_trunc_date(v, e) for v, e in zip(vals, p["everys"])]


def applies(p):
    seq = _seq(p)
    # The stale sorted flag claims seq is already sorted asc (if not desc) or desc (if desc).
    # Bug fires whenever seq is NOT actually monotonic in that direction.
    if p["desc"]:
        return any(seq[i] < seq[i + 1] for i in range(len(seq) - 1))
    return any(seq[i] > seq[i + 1] for i in range(len(seq) - 1))


def workaround(p):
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
            out = pl.DataFrame({"t": s}).select(expr)["t"]
        else:
            out = s.dt.date() if mode == "tz_date" else s.dt.truncate("1d")
    else:
        if mode == "per_row_dt":
            vals = [datetime.fromisoformat(v) for v in p["vals"]]
            s = pl.Series("t", vals, dtype=pl.Datetime("us")).sort(descending=p["desc"])
        else:
            vals = [date.fromisoformat(v) for v in p["vals"]]
            s = pl.Series("t", vals, dtype=pl.Date).sort(descending=p["desc"])
        ev = pl.Series("e", p["everys"])
        if p["api"] == "Expr":
            out = pl.DataFrame({"t": s, "e": ev}).select(pl.col("t").dt.truncate(pl.col("e")))["t"]
        else:
            out = s.dt.truncate(ev)

    clean = out.gather(pl.int_range(0, len(out), eager=True))

    def fmt(v):
        if isinstance(v, datetime) and v.tzinfo is not None:
            return v.replace(tzinfo=None).isoformat()
        return v.isoformat()

    return [fmt(clean.min())] + [fmt(v) for v in clean.sort().to_list()]
