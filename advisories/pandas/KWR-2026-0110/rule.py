import random


def sample(rng: random.Random):
    container = rng.choice(["PeriodIndex", "PeriodArray", "Series"])
    freq = rng.choice(["B", "D", "h", "min", "M", "W"])
    start = rng.choice(["2021-10-18", "2021-12-20", "2022-03-07", "2020-02-01"])
    periods = rng.randint(0, 12)
    step = rng.choice([1, 1, 2, 2, 3, 4, -1, -2])
    how = rng.choice(["start", "end"])
    return {"container": container, "freq": freq, "start": start, "periods": periods, "step": step, "how": how}


def applies(p):
    out_len = len(range(p["periods"])[::p["step"]])
    return p["step"] != 1 and out_len >= 2 and (p["how"] == "start" or p["freq"] == "B")


def workaround(p):
    import pandas as pd

    pi = pd.period_range(p["start"], periods=p["periods"], freq=p["freq"])
    idx = list(range(p["periods"]))[::p["step"]]
    sliced = pi.take(idx)
    res = sliced.to_timestamp(how=p["how"])
    return [ts.isoformat() for ts in res]
