import random


def sample(rng: random.Random):
    n = rng.randint(0, 4)
    index_kind = rng.choice(["default", "default", "default", "shifted", "strings", "reversed", "non_contig", "single_gap"])
    if n == 0:
        index = []
    elif index_kind == "default":
        index = list(range(n))
    elif index_kind == "shifted":
        start = rng.choice([1, 10, -2])
        index = list(range(start, start + n))
    elif index_kind == "strings":
        index = ["a", "b", "c", "d"][:n]
    elif index_kind == "reversed":
        index = list(reversed(range(n)))
    elif index_kind == "non_contig":
        index = [5, 2, 9, 4][:n]
    else:
        index = [0, 2, 4, 6][:n]
    name = rng.choice([None, None, None, "dates", "", 0])
    tz = rng.choice([None, None, "UTC", "US/Eastern"])
    dtype = rng.choice([None, "datetime64[s]", "datetime64[ms]", "datetime64[us]"]) if tz is None else None
    start_date = rng.choice(["2026-01-01", "2025-06-15", "2024-02-29"])
    return {"index": index, "name": name, "tz": tz, "dtype": dtype, "start_date": start_date}


def applies(p):
    labels = [str(i) for i in p["index"]]
    default_labels = [str(i) for i in range(len(p["index"]))]
    return labels != default_labels or p.get("name") is not None


def workaround(p):
    import pandas as pd

    dates = pd.date_range(p.get("start_date", "2026-01-01"), periods=len(p["index"]), freq="MS")
    s = pd.Series(dates, index=p["index"], name=p.get("name"))
    if p.get("tz"):
        s = s.dt.tz_localize(p["tz"])
    if p.get("dtype"):
        s = s.astype(p["dtype"])
    out = s.dt.to_pydatetime().set_axis(s.index).rename(s.name)
    return {"index": [str(i) for i in out.index], "name": out.name}
