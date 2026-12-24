import datetime
import random


def sample(rng: random.Random):
    unit = rng.choice(["ns", "us", "ms", "s"])
    tz = rng.choice([None, "UTC", "America/New_York", "Europe/Berlin"])
    container = rng.choice(["series", "frame"])
    field = rng.choice(["year", "month", "day", "hour", "len", "const", "self", "iso", "float"])
    n = rng.randint(1, 5)
    groups = [rng.choice([0, 1, 2]) for _ in range(n)]
    if unit != "ns" and tz is None and rng.random() < 0.25:
        years = [1600, 2020, 2500]
    else:
        years = list(range(2000, 2025))
    values = [
        f"{rng.choice(years)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:00:00"
        for _ in range(n)
    ]
    return {"unit": unit, "tz": tz, "values": values, "groups": groups, "field": field, "container": container}


def applies(p):
    return p["field"] not in ("self", "iso", "float")


def _make_func(field):
    if field == "self":
        return lambda x: x.iloc[0]
    if field == "iso":
        return lambda x: x.iloc[0].isoformat()
    if field == "float":
        return lambda x: float(x.iloc[0].year)
    if field == "len":
        return lambda x: len(x)
    if field == "const":
        return lambda x: 42
    return lambda x: getattr(x.iloc[0], field)


def workaround(p):
    import pyarrow as pa
    import pandas as pd

    unit = p["unit"]
    tz = p["tz"]
    pa_type = pa.timestamp(unit=unit, tz=tz)
    dtype = pd.ArrowDtype(pa_type)
    if tz is not None:
        s = pd.Series(pd.to_datetime(p["values"], utc=True).astype(dtype))
    else:
        dts = [datetime.datetime.fromisoformat(v) for v in p["values"]]
        arr = pa.array(dts, type=pa.timestamp("us")).cast(pa_type)
        s = pd.Series(arr, dtype=dtype)
    np_dtype = f"datetime64[{unit}, {tz}]" if tz is not None else f"datetime64[{unit}]"
    df = pd.DataFrame({"a": p["groups"], "b": s.astype(np_dtype)})
    func = _make_func(p["field"])
    if p.get("container", "series") == "frame":
        result = df.groupby("a").agg(func)["b"]
    else:
        result = df.groupby("a")["b"].agg(func)
    return [str(v) for v in result.tolist()]
