import random


def sample(rng: random.Random):
    ns_part = rng.choice([0, 0, 0, 0, 1, 7, 42, 250, 500, 999])
    us_part = rng.choice([0, 1, 5, 100, 500_000])
    s_part = rng.choice([0, 0, 1, 60, 3600, 86400])
    total = s_part * 1_000_000_000 + us_part * 1000 + ns_part
    if rng.random() < 0.4:
        total = -total
    return {"ns": total}


def applies(p):
    return p["ns"] % 1000 != 0


def workaround(p):
    import pandas as pd

    td = pd.Timedelta(p["ns"], unit="ns")
    floor_s = td.floor("s")
    return float(floor_s // pd.Timedelta(seconds=1) + (td - floor_s) / pd.Timedelta(seconds=1))
