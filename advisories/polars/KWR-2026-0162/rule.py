import datetime
import random
import re

_FMT_PATTERNS = {
    "%Y-%m-%d": r"\d{4}-\d{2}-\d{2}",
    "%Y/%m/%d": r"\d{4}/\d{2}/\d{2}",
    "%Y%m%d": r"\d{8}",
    "%d-%m-%Y": r"\d{2}-\d{2}-\d{4}",
}


def _rand_date(rng: random.Random):
    y = rng.randint(2000, 2026)
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return y, m, d


def _format_val(rng: random.Random, fmt, noisy: bool, allow_dt_for_none: bool = False):
    y, m, d = _rand_date(rng)
    if fmt is None and allow_dt_for_none:
        s = f"{y:04d}-{m:02d}-{d:02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
    elif fmt in ("%Y-%m-%d", None):
        s = f"{y:04d}-{m:02d}-{d:02d}"
    elif fmt == "%Y/%m/%d":
        s = f"{y:04d}/{m:02d}/{d:02d}"
    elif fmt == "%Y%m%d":
        s = f"{y:04d}{m:02d}{d:02d}"
    elif fmt == "%d-%m-%Y":
        s = f"{d:02d}-{m:02d}-{y:04d}"
    elif fmt == "%Y-%m-%d %H:%M":
        s = f"{y:04d}-{m:02d}-{d:02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
    elif fmt == "%Y-%m-%d %H:%M:%S":
        s = f"{y:04d}-{m:02d}-{d:02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
    else:
        s = f"{y:04d}-{m:02d}-{d:02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} +00:00"
    if noisy and fmt is not None:
        prefix = rng.choice(["", "date: ", "["])
        suffix = rng.choice(["", " end", "]"])
        if not prefix and not suffix:
            prefix = "dt="
        s = prefix + s + suffix
    return s


def sample(rng: random.Random):
    api = rng.choice(["expr_strptime", "series_strptime", "expr_to_datetime", "series_to_datetime"])
    if "to_datetime" in api:
        dtype = rng.choice(["Datetime_ns", "Datetime_us", "Datetime_ms", "Datetime_us_UTC"])
        fmt = rng.choice(["%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S %z", None])
    else:
        dtype = rng.choice(["Datetime_ns", "Datetime_us", "Datetime_ms", "Datetime_us_UTC", "Date"])
        fmt = rng.choice(["%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S %z"])
    if dtype == "Date":
        fmt = rng.choice(["%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d-%m-%Y"])
    exact = rng.choice([False, False, True])
    noisy = (not exact) and (fmt is not None) and (rng.random() < 0.35)
    dt_none = (fmt is None) and (rng.random() < 0.3)
    n = rng.randint(1, 4)
    values = []
    for _ in range(n):
        r = rng.random()
        if r < 0.12 and n > 1:
            values.append(None)
        elif r < 0.22 and fmt is not None:
            values.append("not-a-date")
        else:
            values.append(_format_val(rng, fmt, noisy, allow_dt_for_none=dt_none))
    if all(v is None for v in values):
        values[0] = _format_val(rng, fmt, noisy, allow_dt_for_none=dt_none)
    return {"api": api, "dtype": dtype, "fmt": fmt, "exact": exact, "strict": False, "values": values}


def _matches_date_fmt(s: str, fmt: str) -> bool:
    pat = _FMT_PATTERNS.get(fmt)
    if pat:
        m = re.search(pat, s)
        if not m:
            return False
        s = m.group(0)
    try:
        datetime.datetime.strptime(s, fmt)
        return True
    except ValueError:
        return False


def applies(p):
    if p["exact"] or p["strict"]:
        return False
    if p.get("dtype", "Datetime_ns") == "Date":
        return False
    fmt = p["fmt"]
    if fmt is None:
        for v in p["values"]:
            if v is not None:
                return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)) and _matches_date_fmt(v, "%Y-%m-%d")
        return False
    if any(tok in fmt for tok in ("%H", "%M", "%S", "%z", "%Z")):
        return False
    return any(v is not None and _matches_date_fmt(v, fmt) for v in p["values"])


def workaround(p):
    import polars as pl

    dname = p.get("dtype", "Datetime_ns")
    fmt = p["fmt"]
    s = pl.Series("s", p["values"], dtype=pl.String)
    if dname == "Date":
        out = s.str.to_date(format=fmt, exact=p["exact"], strict=p["strict"])
    else:
        tu = "ms" if dname == "Datetime_ms" else ("us" if dname.startswith("Datetime_us") else "ns")
        tz = "UTC" if dname == "Datetime_us_UTC" else None
        out = s.str.to_date(format=fmt, exact=p["exact"], strict=p["strict"]).cast(pl.Datetime(time_unit=tu, time_zone=tz))
    return [None if v is None else v.isoformat() for v in out.to_list()]
