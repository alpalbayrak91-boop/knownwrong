import random
from datetime import date, timedelta


def sample(rng: random.Random):
    base = date(2023, 1, 1)
    d1 = base + timedelta(days=rng.randint(0, 60))
    d2 = base + timedelta(days=rng.randint(0, 60))
    weekmask = rng.choice(["1111100", "1111100", "1111001", "1111111", "1010100"])
    holidays = []
    if rng.random() < 0.4:
        holidays = [(base + timedelta(days=rng.randint(0, 60))).isoformat() for _ in range(rng.randint(1, 3))]
    return {"begin": d1.isoformat(), "end": d2.isoformat(), "weekmask": weekmask, "holidays": holidays}


def applies(p):
    begin = date.fromisoformat(p["begin"])
    end = date.fromisoformat(p["end"])
    if begin <= end:
        return False
    wm = p["weekmask"]
    hols = {date.fromisoformat(h) for h in p["holidays"]}
    b_valid = wm[begin.weekday()] == "1" and begin not in hols
    e_valid = wm[end.weekday()] == "1" and end not in hols
    return b_valid != e_valid


def workaround(p):
    import numpy as np

    begin = np.datetime64(p["begin"], "D")
    end = np.datetime64(p["end"], "D")
    one = np.timedelta64(1, "D")
    if begin > end:
        return int(-np.busday_count(end + one, begin + one, weekmask=p["weekmask"], holidays=p["holidays"]))
    return int(np.busday_count(begin, end, weekmask=p["weekmask"], holidays=p["holidays"]))
