import random


def sample(rng: random.Random):
    n = rng.randint(4, 7)
    index = sorted(rng.sample(range(0, 20), n)) if rng.random() < 0.35 else rng.sample(range(0, 20), n)
    key = [rng.choice([1, 2, 3]) for _ in range(n)]
    v = [float(rng.randint(1, 50) + i * 0.25) for i in range(n)]
    return {
        "target": rng.choice(["frame", "frame", "series"]),
        "index": index,
        "key": key,
        "v": v,
        "mode": rng.choice(["reverse", "sort_index", "drop_last", "identity"]),
        "sort": rng.choice([True, False]),
    }


def applies(p):
    if p.get("target", "frame") != "frame" or p["mode"] == "identity":
        return False
    for k in set(p["key"]):
        pos = [i for i, kk in enumerate(p["key"]) if kk == k]
        if len(pos) < 2:
            continue
        labels = [p["index"][i] for i in pos]
        if labels != sorted(labels):
            return True
    return False


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"key": p["key"], "v": p["v"]}, index=p["index"])
    mode = p["mode"]

    def udf(x):
        if mode == "reverse":
            res = x[::-1]
        elif mode == "sort_index":
            res = x.sort_index()
        elif mode == "drop_last":
            res = x.iloc[:-1] if len(x) > 1 else x
        else:
            res = x
        return res.reindex(x.index)

    gb = df.groupby("key", sort=p.get("sort", True))
    out = gb["v"].transform(udf) if p.get("target", "frame") == "series" else gb.transform(udf)
    vals = out.tolist() if p.get("target", "frame") == "series" else out["v"].tolist()
    return [None if pd.isna(v) else float(v) for v in vals]
