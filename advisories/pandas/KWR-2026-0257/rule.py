"""Condition and workaround for KWR-2026-0257."""

_UNIT_NS = {"s": 10 ** 9, "ms": 10 ** 6, "us": 10 ** 3, "ns": 1}


def sample(rng):
    offset = rng.choice(["CustomBusinessMonthBegin", "CustomBusinessMonthEnd"])
    unit = rng.choice(["s", "ms", "us", "ns"])
    ns = rng.choice([
        0,
        1,
        -1,
        500,
        500_000,
        -500_000,
        10 ** 3,
        10 ** 6,
        10 ** 9,
        10 ** 9 + 1,
    ])
    date = rng.choice(["2016-01-01", "2016-01-15", "2020-03-31", "2022-07-04", "2024-12-31"])
    n = rng.choice([-2, -1, 1, 2])
    op = rng.choice(["add", "sub"])
    container = rng.choice(["index", "series"])
    tz = rng.choice([None, "UTC"])
    return {
        "offset": offset,
        "unit": unit,
        "ns": ns,
        "date": date,
        "n": n,
        "op": op,
        "container": container,
        "tz": tz,
    }


def applies(p):
    unit = p["unit"]
    if unit == "ns":
        return False
    return p["ns"] % _UNIT_NS[unit] != 0


def workaround(p):
    import pandas as pd

    date_str = p.get("date", "2016-01-01")
    dti = pd.DatetimeIndex([date_str]).as_unit(p["unit"])
    if p.get("tz"):
        dti = dti.tz_localize(p["tz"])
    obj = pd.Series(dti) if p.get("container") == "series" else dti
    if p.get("container") == "series":
        obj = obj.dt.as_unit("ns")
    else:
        obj = obj.as_unit("ns")
    n = p.get("n", 1)
    offset = getattr(pd.offsets, p["offset"])(
        n=n,
        offset=pd.Timedelta(p["ns"], unit="ns"),
    )
    result = (obj - offset) if p.get("op") == "sub" else (obj + offset)
    val = result.iloc[0] if p.get("container") == "series" else result[0]
    return int(val.as_unit("ns").value)
