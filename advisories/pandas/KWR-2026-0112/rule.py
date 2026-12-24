import random


def sample(rng: random.Random):
    unit = rng.choice(["ns", "us", "ms", "s"])
    tz = rng.choice([None, "UTC", "America/New_York", "Europe/Berlin"])
    container = rng.choice(["series", "frame"])
    field = rng.choice(["year", "month", "day", "len", "const", "self", "iso", "float"])
    n = rng.randint(1, 5)
    groups = [rng.choice([0, 1, 2]) for _ in range(n)]
    values = [f"{rng.randint(2000, 2024)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}" for _ in range(n)]
    return {"unit": unit, "tz": tz, "values": values, "groups": groups, "field": field, "container": container}


def applies(p):
    return p["field"] in ("year", "month", "day", "len", "const")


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

    dtype = pd.ArrowDtype(pa.timestamp(unit=p["unit"], tz=p["tz"]))
    dti = pd.to_datetime(p["values"], utc=(p["tz"] is not None)).astype(dtype)
    np_dtype = f"datetime64[ns, {p['tz']}]" if p["tz"] is not None else "datetime64[ns]"
    df = pd.DataFrame({"a": p["groups"], "b": dti.astype(np_dtype)})
    func = _make_func(p["field"])
    if p.get("container", "series") == "frame":
        result = df.groupby("a").agg(func)["b"]
    else:
        result = df.groupby("a")["b"].agg(func)
    return [str(v) for v in result.tolist()]
