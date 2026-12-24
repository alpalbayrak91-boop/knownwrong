import random


def sample(rng: random.Random):
    mode = rng.choice(["two_key", "nan_first", "three_key", "single_key", "both_cat"])
    observed = rng.choice([False, False, False, True])
    sort = rng.choice([True, False])
    dropna = rng.choice([True, True, True, False])
    op = rng.choice(["sum", "mean", "count", "size", "max", "last"])
    api = rng.choice(["df", "series"])
    ordered = rng.choice([False, True])
    cats = rng.choice([[1, 2], [1, 2, 3]])

    nrows = rng.randint(3, 6)
    date_pool = ["d1", "d2", "d3"][:rng.choice([2, 3])]
    dates = [rng.choice(date_pool) for _ in range(nrows)]
    sector = [rng.choice(cats) for _ in range(nrows)]
    metric = [float(rng.randint(1, 20)) for _ in range(nrows)]

    nan_where = rng.choice(["none", "cat", "cat", "noncat", "both_diff_rows"])
    if nan_where == "cat":
        idx = rng.randrange(nrows)
        sector[idx] = None
        metric[idx] = float(rng.randint(25, 45))
    elif nan_where == "noncat":
        idx = rng.randrange(nrows)
        dates[idx] = None
        metric[idx] = float(rng.randint(25, 45))
    elif nan_where == "both_diff_rows" and nrows >= 2:
        i1, i2 = rng.sample(range(nrows), 2)
        dates[i1] = None
        metric[i1] = float(rng.randint(25, 45))
        sector[i2] = None
        metric[i2] = float(rng.randint(25, 45))

    if all(d is None or s is None for d, s in zip(dates, sector)):
        dates[0] = date_pool[0]
        sector[0] = cats[0]

    p = {
        "dates": dates,
        "sector": sector,
        "metric": metric,
        "categories": cats,
        "observed": observed,
        "sort": sort,
        "dropna": dropna,
        "op": op,
        "api": api,
        "ordered": ordered,
    }
    if mode == "single_key":
        p["single_key"] = True
    elif mode == "nan_first":
        p["nan_first"] = True
    elif mode == "three_key":
        p["extra"] = [rng.choice(["x", "y"]) for _ in range(nrows)]
    elif mode == "both_cat":
        p["date_cat"] = True
    return p


def applies(p):
    if p["observed"] or not p.get("dropna", True):
        return False
    if p.get("single_key") or p.get("date_cat"):
        return False

    dates = p["dates"]
    sector = p["sector"]
    extra = p.get("extra")
    n = len(dates)

    if p.get("sort", True):
        return any(dates[i] is None or sector[i] is None or (extra is not None and extra[i] is None) for i in range(n))

    ob_order = []
    for i in range(n):
        nc = (dates[i], extra[i]) if extra is not None else (dates[i],)
        if any(v is None for v in nc):
            continue
        if nc not in ob_order:
            ob_order.append(nc)
    if not ob_order:
        return False

    for i in range(n):
        nc = (dates[i], extra[i]) if extra is not None else (dates[i],)
        if any(v is None for v in nc):
            return True
        if sector[i] is None and ob_order.index(nc) > 0:
            return True
    return False


def workaround(p):
    import pandas as pd

    if p.get("single_key"):
        keys = ["sector"]
    elif p.get("nan_first"):
        keys = ["sector", "dates"]
    elif "extra" in p:
        keys = ["dates", "sector", "extra"]
    else:
        keys = ["dates", "sector"]

    data = {"metric": p["metric"]}
    for k in keys:
        if k == "sector":
            data["sector"] = pd.Categorical(p["sector"], categories=p["categories"], ordered=p.get("ordered", False))
        elif k == "dates":
            data["dates"] = pd.Categorical(p["dates"]) if p.get("date_cat") else p["dates"]
        elif k == "extra":
            data["extra"] = p["extra"]

    df = pd.DataFrame(data)
    op = p.get("op", "sum")
    kw = {"observed": p["observed"], "sort": p.get("sort", True), "dropna": False}
    if p.get("api") == "series":
        gb = df["metric"].groupby([df[k] for k in keys], **kw)
        out = getattr(gb, op)()
    else:
        gb = df.groupby(keys, **kw)
        out = gb.size() if op == "size" else getattr(gb["metric"], op)()

    if p.get("dropna", True):
        if isinstance(out.index, pd.MultiIndex):
            keep = [not any(pd.isna(v) for v in idx) for idx in out.index]
        else:
            keep = ~out.index.isna()
        out = out[keep]

    def norm_key(k):
        def _one(x):
            if x is None or (isinstance(x, float) and x != x):
                return "NA"
            if isinstance(x, float) and x.is_integer():
                return str(int(x))
            return str(x)
        if isinstance(k, tuple):
            return tuple(_one(x) for x in k)
        return _one(k)

    return sorted([[str(norm_key(k)), None if pd.isna(v) else float(v)] for k, v in out.items()])
