from datetime import date, datetime
import random

EPOCH_DATE = date(1970, 1, 1)
EPOCH_DT = datetime(1970, 1, 1)
I64_MIN = -(2 ** 63)
I64_MAX = 2 ** 63 - 1
UNIT_SCALE = {"ms": 10 ** 3, "us": 10 ** 6, "ns": 10 ** 9}


def sample(rng: random.Random):
    kind = rng.choice(["date", "datetime", "duration"])
    api = rng.choice(["Series", "Expr", "DataFrame", "LazyFrame"])
    n = rng.randint(1, 3)

    if kind == "date":
        from_unit = None
        to_unit = rng.choice(["ns", "ns", "us", "ms"])
        pool = [
            [1600, 1, 1],
            [1677, 9, 21],
            [1677, 9, 22],
            [2025, 6, 15],
            [2262, 4, 11],
            [2262, 4, 12],
            [3000, 1, 1],
            None,
        ]
        vals = [rng.choice(pool) for _ in range(n)]
    elif kind == "datetime":
        from_unit = rng.choice(["ms", "us"])
        to_unit = rng.choice(["ns", "ns", "us", "ms"])
        pool = [
            [1600, 1, 1, 0, 0, 0],
            [1677, 9, 21, 0, 12, 43],
            [1677, 9, 21, 0, 12, 44],
            [2025, 6, 15, 12, 30, 0],
            [2262, 4, 11, 23, 47, 16],
            [2262, 4, 11, 23, 47, 17],
            [3500, 1, 1, 0, 0, 0],
            None,
        ]
        vals = [rng.choice(pool) for _ in range(n)]
    else:
        from_unit = rng.choice(["ms", "us", "ns"])
        to_unit = rng.choice(["ms", "us", "ns"])
        pool = [-(10 ** 16), -(10 ** 13), -1000, 0, 1000, 10 ** 13, 10 ** 16, None]
        vals = [rng.choice(pool) for _ in range(n)]

    return {
        "kind": kind,
        "vals": vals,
        "from_unit": from_unit,
        "to_unit": to_unit,
        "api": api,
    }


def _overflows(p, v):
    if v is None:
        return False
    kind = p["kind"]
    to_scale = UNIT_SCALE[p["to_unit"]]
    if kind == "date":
        ticks = (date(*v) - EPOCH_DATE).days * 86400 * to_scale
        return not (I64_MIN <= ticks <= I64_MAX)
    from_scale = UNIT_SCALE[p["from_unit"]]
    if to_scale <= from_scale:
        return False
    mult = to_scale // from_scale
    if kind == "datetime":
        delta = datetime(*v) - EPOCH_DT
        src_ticks = (delta.days * 86400 + delta.seconds) * from_scale
        return not (I64_MIN <= src_ticks * mult <= I64_MAX)
    return not (I64_MIN <= v * mult <= I64_MAX)


def applies(p):
    return any(_overflows(p, v) for v in p["vals"])


def workaround(p):
    import polars as pl

    kind = p["kind"]
    to_scale = UNIT_SCALE[p["to_unit"]]
    if kind == "date":
        vals = [None if v is None else date(*v) for v in p["vals"]]
        s = pl.Series("x", vals, dtype=pl.Date)
        to_dt = pl.Datetime(p["to_unit"])
        factor = 86400 * to_scale
        phys = s.cast(pl.Int64)
    elif kind == "datetime":
        vals = [None if v is None else datetime(*v) for v in p["vals"]]
        s = pl.Series("x", vals, dtype=pl.Datetime(p["from_unit"]))
        to_dt = pl.Datetime(p["to_unit"])
        from_scale = UNIT_SCALE[p["from_unit"]]
        factor = to_scale // from_scale if to_scale > from_scale else 1
        phys = s.cast(pl.Int64)
    else:
        s = pl.Series("x", p["vals"], dtype=pl.Int64).cast(pl.Duration(p["from_unit"]))
        to_dt = pl.Duration(p["to_unit"])
        from_scale = UNIT_SCALE[p["from_unit"]]
        factor = to_scale // from_scale if to_scale > from_scale else 1
        phys = s.cast(pl.Int64)

    lo = -(2 ** 63 // factor)
    hi = (2 ** 63 - 1) // factor
    in_range = (phys >= lo) & (phys <= hi)
    safe = pl.DataFrame({"x": s, "ok": in_range}).select(
        pl.when(pl.col("ok")).then(pl.col("x")).cast(to_dt, strict=False)
    )["x"]
    if kind == "duration":
        return safe.cast(pl.Int64).to_list()
    return [None if v is None else v.isoformat() for v in safe.to_list()]
