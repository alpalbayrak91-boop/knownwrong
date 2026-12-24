from datetime import date, datetime, timedelta
import random

EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
EPOCH_DT = datetime(1970, 1, 1)
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1


def sample(rng: random.Random):
    kind = rng.choice(["tz", "date_ns", "dt_ns", "dt_date"])
    desc = rng.choice([False, True])
    n = rng.randint(3, 6)

    if kind == "tz":
        slots = [rng.randint(0, 7) for _ in range(n)]
        return {"kind": "tz", "slots": slots, "desc": desc}
    if kind == "date_ns":
        pool = ["0001-01-01", "1600-01-01", "1969-12-31", "2000-05-05", "2100-01-01", "3000-01-01", "9999-12-31"]
        return {"kind": "date_ns", "values": [rng.choice(pool) for _ in range(n)], "desc": desc}
    if kind == "dt_ns":
        unit = rng.choice(["us", "ms"])
        pool = [
            "0001-01-01T00:00:00",
            "1600-01-01T00:00:00",
            "1969-12-31T00:00:00",
            "2000-05-05T00:00:00",
            "2100-01-01T00:00:00",
            "3000-01-01T00:00:00",
            "9999-12-31T00:00:00",
        ]
        return {"kind": "dt_ns", "unit": unit, "values": [rng.choice(pool) for _ in range(n)], "desc": desc}
    pool = [-(1 << 62), -(1 << 61), -86400000, 0, 86400000, 1 << 61, 1 << 62]
    return {"kind": "dt_date", "ms": [rng.choice(pool) for _ in range(n)], "desc": desc}


def _null_mask(p):
    kind = p["kind"]
    if kind == "tz":
        slots = sorted(p["slots"], reverse=p["desc"])
        return [(datetime(2021, 3, 14, 1) + timedelta(minutes=30 * i)).hour == 2 for i in slots]
    if kind == "date_ns":
        ds = sorted([date.fromisoformat(v) for v in p["values"]], reverse=p["desc"])
        return [not (I64_MIN <= (d.toordinal() - EPOCH_ORDINAL) * 86400 * 10**9 <= I64_MAX) for d in ds]
    if kind == "dt_ns":
        dts = sorted([datetime.fromisoformat(v) for v in p["values"]], reverse=p["desc"])
        return [
            not (I64_MIN <= ((dt - EPOCH_DT).days * 86400 + (dt - EPOCH_DT).seconds) * 10**9 <= I64_MAX)
            for dt in dts
        ]
    ms_list = sorted(p["ms"], reverse=p["desc"])
    return [not (I32_MIN <= (m // 86400000) <= I32_MAX) for m in ms_list]


def applies(p):
    is_null = _null_mask(p)
    null_count = sum(is_null)
    if null_count == 0 or null_count == len(is_null):
        return False
    all_start = all(is_null[:null_count])
    all_end = all(is_null[-null_count:])
    return not (all_start or all_end)


def workaround(p):
    import polars as pl

    kind = p["kind"]
    if kind == "tz":
        vals = [datetime(2021, 3, 14, 1) + timedelta(minutes=30 * i) for i in p["slots"]]
        s = pl.Series("t", vals, dtype=pl.Datetime("us")).sort(descending=p["desc"])
        out = s.dt.replace_time_zone("America/New_York", non_existent="null")
    elif kind == "date_ns":
        vals = [date.fromisoformat(v) for v in p["values"]]
        s = pl.Series("t", vals, dtype=pl.Date).sort(descending=p["desc"])
        out = s.cast(pl.Datetime("ns"), strict=False)
    elif kind == "dt_ns":
        vals = [datetime.fromisoformat(v) for v in p["values"]]
        s = pl.Series("t", vals, dtype=pl.Datetime(p["unit"])).sort(descending=p["desc"])
        out = s.cast(pl.Datetime("ns"), strict=False)
    else:
        s = pl.Series("t", p["ms"], dtype=pl.Int64).cast(pl.Datetime("ms")).sort(descending=p["desc"])
        out = s.cast(pl.Date, strict=False)

    clean = out.gather(pl.int_range(0, len(out), eager=True))

    def iso(v):
        return None if v is None else v.isoformat()

    df = pl.DataFrame({"t": clean}).group_by("t").len().sort("t")
    rows = sorted([(iso(v), int(c)) for v, c in df.rows()], key=lambda r: (r[0] is not None, r[0] or ""))
    return [iso(clean.min()), iso(clean.max()), int(clean.n_unique()), rows]
