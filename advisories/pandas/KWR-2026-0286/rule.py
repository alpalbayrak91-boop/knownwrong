import datetime
import random


def sample(rng: random.Random):
    mode = rng.choice(["grouper_and_id", "grouper_and_id", "level_and_id", "plain_bins", "no_freq"])
    order = rng.choice(["grouper_first", "id_first"])
    api = "series" if (mode == "level_and_id" and rng.random() < 0.5) else "df"
    sort = rng.choice([True, False])
    freq = None if mode == "no_freq" else rng.choice(["D", "12H", "1H"])

    n = rng.randint(1, 6)
    base = datetime.datetime(2000, 1, 1, 0, 0)
    hours_pool = [0, 6, 9, 12, 18, 24, 27, 36, 45, 48, 72]
    times = sorted((base + datetime.timedelta(hours=rng.choice(hours_pool))).strftime("%Y-%m-%dT%H:%M") for _ in range(n))
    ids = [rng.choice(["a", "b", "c"]) for _ in range(n)]

    return {
        "times": times,
        "ids": ids,
        "freq": freq,
        "mode": mode,
        "order": order,
        "api": api,
        "sort": sort,
    }


def applies(p):
    if p["mode"] not in ("grouper_and_id", "level_and_id") or not p["freq"]:
        return False
    bins = set()
    for text in p["times"]:
        t = datetime.datetime.fromisoformat(text)
        if p["freq"] == "D":
            b = (t.year, t.month, t.day)
        elif p["freq"] == "12H":
            b = (t.year, t.month, t.day, t.hour // 12)
        elif p["freq"] == "1H":
            b = (t.year, t.month, t.day, t.hour)
        else:
            b = text
        bins.add(b)
    return len(bins) < len(p["times"])


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"id": p["ids"], "b": pd.to_datetime(p["times"])})
    sort = p.get("sort", True)
    order = p.get("order", "grouper_first")
    mode = p["mode"]

    if p["freq"] is None:
        df["bin"] = df["b"]
    else:
        df["bin"] = df["b"].dt.floor(p["freq"])
    keys = ["bin", "id"] if order == "grouper_first" else ["id", "bin"]
    g = df.groupby(keys, sort=sort)

    result = []
    for k, rows in g.groups.items():
        if order == "id_first":
            other, stamp = k
        else:
            stamp, other = k
        if mode == "level_and_id":
            rlist = sorted(df.loc[rows, "b"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist())
        else:
            rlist = sorted(int(i) for i in rows)
        result.append([stamp.isoformat(), str(other), rlist])
    return sorted(result)
