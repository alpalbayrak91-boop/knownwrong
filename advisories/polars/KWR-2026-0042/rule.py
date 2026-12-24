import random

FACTORS = {("ns", "us"): 1_000, ("ns", "ms"): 1_000_000, ("us", "ms"): 1_000}


def _rand_dt(rng):
    year = rng.choice([1968, 1969, 1970, 1971, 2000])
    month = rng.choice([1, 6, 12])
    day = rng.choice([1, 15, 28]) if month != 12 else rng.choice([1, 31])
    hour = rng.choice([0, 12, 23])
    minute = rng.choice([0, 30, 59])
    second = rng.choice([0, 45, 59])
    us = rng.choice([0, 1, 999, 1000, 1001, 1500, 999000, 999001, 999999])
    return [year, month, day, hour, minute, second, us]


def sample(rng: random.Random):
    api = rng.choice([
        "series", "dataframe",
        "series_cast_tu", "expr_cast_tu",
        "series_cast", "expr_cast",
    ])
    tz = rng.choice([None, "UTC", "America/New_York"])
    n = rng.randint(1, 4)
    if api in ("series", "dataframe"):
        src = "us"
        dst = rng.choice(["ms", "ms", "us", "ns"])
        values = [None if rng.random() < 0.2 else _rand_dt(rng) for _ in range(n)]
    else:
        src, dst = rng.choice([
            ("ns", "us"), ("ns", "ms"), ("us", "ms"),
            ("ns", "us"), ("ns", "ms"), ("us", "ms"),
            ("ms", "us"), ("us", "ns"), ("us", "us"), ("ms", "ms"),
        ])
        choices = [-1_000_001, -1_000_000, -1001, -1000, -1, 0, 1, 1000, 1001, 1_000_001]
        values = [None if rng.random() < 0.2 else rng.choice(choices) for _ in range(n)]
    return {"api": api, "src": src, "dst": dst, "tz": tz, "values": values}


def applies(p):
    if p["api"] not in ("series", "dataframe", "series_cast_tu", "expr_cast_tu"):
        return False
    pair = (p["src"], p["dst"])
    if pair not in FACTORS:
        return False
    factor = FACTORS[pair]
    for v in p["values"]:
        if v is None:
            continue
        if isinstance(v, int):
            if v < 0 and v % factor != 0:
                return True
        else:
            if v[0] < 1970 and v[6] % factor != 0:
                return True
    return False


def workaround(p):
    from datetime import datetime, timezone
    import polars as pl

    api, src, dst, tz = p["api"], p["src"], p["dst"], p["tz"]
    if api in ("series", "dataframe"):
        dts = [
            None if v is None else (datetime(*v, tzinfo=timezone.utc) if tz else datetime(*v))
            for v in p["values"]
        ]
        s0 = pl.Series("t", dts, dtype=pl.Datetime("us", tz))
    else:
        s0 = pl.Series("t", p["values"], dtype=pl.Datetime(src, tz))
    s = s0.cast(pl.Datetime(dst, tz))
    return [None if v is None else int(v) for v in s.dt.epoch(dst).to_list()]
