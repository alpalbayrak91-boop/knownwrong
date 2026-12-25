import random
from datetime import date, timedelta


def sample(rng: random.Random):
    base = date(2023, 1, 1)
    weekmask = rng.choice(["1111100", "1111100", "0111110", "1111001", "1111111", "1010100", "0000011"])
    holidays = []
    if rng.random() < 0.45:
        holidays = [(base + timedelta(days=rng.randint(0, 60))).isoformat() for _ in range(rng.randint(1, 3))]
    use_busdaycal = rng.choice([False, True])
    if rng.random() < 0.3:
        k = rng.randint(1, 3)
        b_out = [(base + timedelta(days=rng.randint(0, 60))).isoformat() for _ in range(k)]
        e_out = [(base + timedelta(days=rng.randint(0, 60))).isoformat() for _ in range(k)]
    else:
        b_out = (base + timedelta(days=rng.randint(0, 60))).isoformat()
        e_out = (base + timedelta(days=rng.randint(0, 60))).isoformat()
    return {"begin": b_out, "end": e_out, "weekmask": weekmask, "holidays": holidays, "use_busdaycal": use_busdaycal}


def _pair_applies(b_str, e_str, wm, hols):
    begin = date.fromisoformat(b_str)
    end = date.fromisoformat(e_str)
    if begin <= end:
        return False
    b_valid = wm[begin.weekday()] == "1" and begin not in hols
    e_valid = wm[end.weekday()] == "1" and end not in hols
    return b_valid != e_valid


def applies(p):
    wm = p["weekmask"]
    hols = {date.fromisoformat(h) for h in p["holidays"]}
    if isinstance(p["begin"], list):
        return any(_pair_applies(b, e, wm, hols) for b, e in zip(p["begin"], p["end"]))
    return _pair_applies(p["begin"], p["end"], wm, hols)


def workaround(p):
    import numpy as np

    b = np.asarray(p["begin"], dtype="datetime64[D]")
    e = np.asarray(p["end"], dtype="datetime64[D]")
    one = np.timedelta64(1, "D")
    if p.get("use_busdaycal"):
        kw = {"busdaycal": np.busdaycalendar(weekmask=p["weekmask"], holidays=p["holidays"])}
    else:
        kw = {"weekmask": p["weekmask"], "holidays": p["holidays"]}
    res = np.where(b > e, -np.busday_count(e + one, b + one, **kw), np.busday_count(b, e, **kw))
    return res.tolist() if isinstance(p["begin"], list) else int(res)
