import random


def sample(rng: random.Random):
    n = rng.randint(2, 8)
    idx_kind = rng.choice(["sorted", "unsorted", "reversed"])
    if idx_kind == "sorted":
        index = sorted(rng.sample(range(0, 30), n))
    elif idx_kind == "reversed":
        index = list(range(n - 1, -1, -1))
    else:
        index = rng.sample(range(0, 30), n)
    ng = rng.choice([1, 2, 3])
    key = [rng.randint(1, ng) for _ in range(n)]
    v_kind = rng.choice(["distinct", "distinct", "repeated", "constant"])
    if v_kind == "constant":
        c = float(rng.randint(1, 5))
        v = [c] * n
    elif v_kind == "repeated":
        v = [float(rng.choice([1, 2, 3])) for _ in range(n)]
    else:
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
    mode = p["mode"]
    for k in set(p["key"]):
        pos = [i for i, kk in enumerate(p["key"]) if kk == k]
        if len(pos) < 2:
            continue
        labels = [p["index"][i] for i in pos]
        if labels == sorted(labels):
            continue
        vals = [float(p["v"][i]) for i in pos]
        if mode == "reverse":
            res_labels, res_vals = labels[::-1], vals[::-1]
        elif mode == "sort_index":
            pairs = sorted(zip(labels, vals), key=lambda t: t[0])
            res_labels, res_vals = [t[0] for t in pairs], [t[1] for t in pairs]
        elif mode == "drop_last":
            res_labels, res_vals = labels[:-1], vals[:-1]
        else:
            continue
        by_lbl = dict(zip(res_labels, res_vals))
        expected_vals = [by_lbl.get(lbl, None) for lbl in labels]
        buggy_vals = [by_lbl.get(lbl, None) for lbl in sorted(labels)]
        if expected_vals != buggy_vals:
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
