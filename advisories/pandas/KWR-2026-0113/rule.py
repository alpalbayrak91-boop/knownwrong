import random


def sample(rng: random.Random):
    container = rng.choice(["dti", "series"])
    if container == "dti":
        op = rng.choice(["max", "min"])
    else:
        op = rng.choice(["max", "min", "median"])
    unit = rng.choice(["s", "ms", "us", "ns"])
    skipna = rng.random() < 0.8
    order = rng.choice(["unsorted", "inc", "dec", "single"])
    pool = [
        "1970-01-01 00:00:00",
        "2015-09-19 09:02:00",
        "2015-09-19 14:14:00",
        "2015-09-22 08:31:00",
        "2019-03-03 03:03:00",
        "2020-01-01 00:00:00",
        "2021-06-15 12:30:00",
    ]
    if order == "single":
        vals = [rng.choice(pool)]
    else:
        k = 3 if op == "median" else rng.choice([2, 3, 4])
        vals = rng.sample(pool, k)
        if order == "inc":
            vals = sorted(vals)
        elif order == "dec":
            vals = sorted(vals, reverse=True)
        else:
            # ensure not sorted ascending
            vals = sorted(vals)
            vals[0], vals[-1] = vals[-1], vals[0]
    if rng.random() < 0.25 and (op != "median" or len(vals) == 3):
        if op == "median":
            # keep odd number of non-nulls by inserting None without removing
            vals = list(vals) + [None]
        else:
            pos = rng.randrange(len(vals))
            vals[pos] = None
    return {
        "container": container,
        "op": op,
        "unit": unit,
        "skipna": skipna,
        "values": vals,
    }


def applies(p):
    if p["unit"] == "ns":
        return False
    vals = p["values"]
    non_null = [v for v in vals if v is not None]
    has_na = len(non_null) < len(vals)
    if not non_null or (not p["skipna"] and has_na):
        return False
    if p["op"] == "max":
        ans = max(non_null)
    elif p["op"] == "min":
        ans = min(non_null)
    else:
        s = sorted(non_null)
        ans = s[len(s) // 2]
    if ans == "1970-01-01 00:00:00":
        return False
    if p["container"] == "series":
        return True
    # DatetimeIndex: monotonic increasing without NaT uses fast path
    if not has_na and vals == sorted(vals):
        return False
    return True


def workaround(p):
    import pandas as pd

    idx = pd.DatetimeIndex(p["values"]).astype("datetime64[%s]" % p["unit"]).astype("datetime64[ns]")
    obj = idx if p["container"] == "dti" else pd.Series(idx)
    res = getattr(obj, p["op"])(skipna=p["skipna"])
    return None if pd.isna(res) else res.isoformat()
