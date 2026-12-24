import random


def _multiplier(freq):
    end = 0
    while end < len(freq) and freq[end].isdigit():
        end += 1
    return int(freq[:end]) if end > 0 else 1


def sample(rng: random.Random):
    container = rng.choice(["PeriodIndex", "PeriodArray", "Series", "DataFrame"])
    if container in ("Series", "DataFrame"):
        op = rng.choice(["sub", "rsub", "m_sub", "m_rsub"])
    else:
        op = rng.choice(["sub", "rsub"])
    freq = rng.choice(["1h", "2h", "3h", "1D", "2D", "3D", "1min", "2min", "1s", "5s", "1M", "2M", "1B", "2B", "1W", "2W"])
    n = rng.randint(0, 5)
    nat_prob = 0.0 if container == "PeriodArray" else 0.2
    ordinals = [None if rng.random() < nat_prob else rng.randint(0, 6) for _ in range(n)]
    other = None if rng.random() < 0.1 else rng.randint(0, 6)
    return {"container": container, "op": op, "freq": freq, "ordinals": ordinals, "other": other}


def applies(p):
    if _multiplier(p["freq"]) <= 1 or p["other"] is None:
        return False
    return any(o is not None and o != p["other"] for o in p["ordinals"])


def workaround(p):
    import pandas as pd

    base = pd.period_range("2021-01-01", periods=10, freq=p["freq"])
    vals = [pd.NaT if o is None else base[o] for o in p["ordinals"]]
    pi = pd.PeriodIndex(vals, freq=p["freq"])
    other = pd.NaT if p["other"] is None else base[p["other"]]
    if p["op"] in ("rsub", "m_rsub"):
        diff = [pd.NaT if pd.isna(x) or pd.isna(other) else other - x for x in pi]
    else:
        diff = [pd.NaT if pd.isna(x) or pd.isna(other) else x - other for x in pi]
    return [None if str(d) == "NaT" else int(d.n) for d in diff]
