import random


def sample(rng: random.Random):
    n = rng.randint(0, 4)
    index_kind = rng.choice([
        "default", "default", "default", "default",
        "shifted", "strings", "str_digits", "floats", "reversed", "non_contig",
    ])
    if n == 0:
        index = []
    elif index_kind == "default":
        index = list(range(n))
    elif index_kind == "shifted":
        start = rng.choice([1, 10, -2])
        index = list(range(start, start + n))
    elif index_kind == "strings":
        index = ["a", "b", "c", "d"][:n]
    elif index_kind == "str_digits":
        index = [str(i) for i in range(n)]
    elif index_kind == "floats":
        index = [float(i) for i in range(n)]
    elif index_kind == "reversed":
        index = list(reversed(range(n)))
    else:
        index = [5, 2, 9, 4][:n]
    index_name = rng.choice([None, None, None, None, "row_id", ""])
    name = rng.choice([None, None, None, None, "dates", "", 0])
    tz = rng.choice([None, None, "UTC", "US/Eastern"])
    dtype = rng.choice([None, "datetime64[s]", "datetime64[ms]", "datetime64[us]"]) if tz is None else None
    start_date = rng.choice(["2026-01-01", "2025-06-15", "2024-02-29"])
    return {
        "index": index,
        "index_name": index_name,
        "name": name,
        "tz": tz,
        "dtype": dtype,
        "start_date": start_date,
    }


def applies(p):
    idx = p["index"]
    is_default_int = (
        len(idx) == 0
        or (all(type(i) is int for i in idx) and idx == list(range(len(idx))))
    )
    return (
        not is_default_int
        or p.get("index_name") is not None
        or p.get("name") is not None
    )


def workaround(p):
    import pandas as pd

    dates = pd.date_range(p.get("start_date", "2026-01-01"), periods=len(p["index"]), freq="MS")
    idx = pd.Index(p["index"], name=p.get("index_name"))
    s = pd.Series(dates, index=idx, name=p.get("name"))
    if p.get("tz"):
        s = s.dt.tz_localize(p["tz"])
    if p.get("dtype"):
        s = s.astype(p["dtype"])
    out = s.dt.to_pydatetime().set_axis(s.index).rename(s.name)
    vals = out.index.tolist()
    return {
        "index": vals,
        "index_types": [str(type(i)) for i in vals],
        "index_name": out.index.name,
        "name": out.name,
    }
