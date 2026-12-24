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

    dates = ["d1", "d1", "d2", "d2", "d2"]
    sector = [1, 2, 1, 2, 1]
    metric = [10.0, 5.0, 25.0, 20.0, 28.0]

    nan_where = rng.choice(["none", "cat_d2", "cat_d1", "noncat", "both_same_row"])
    if nan_where == "cat_d2":
        dates = ["d1", "d1", "d2", "d2", "d2"]
        sector[4] = None
    elif nan_where == "cat_d1":
        dates = ["d1", "d1", "d1", "d2", "d2"]
        sector[2] = None
    elif nan_where == "noncat":
        dates[4] = None
    elif nan_where == "both_same_row":
        dates[4] = None
        sector[4] = None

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
        p["extra"] = ["x", "x", "x", "x", "x"]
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
    n = len(dates)

    # With sort=True, any negative id (missing non-cat or cat key) gets remapped to a real group.
    if p.get("sort", True):
        return any(dates[i] is None or sector[i] is None for i in range(n))

    # With sort=False, ob_ids == -1 stays negative (dropped), while missing categorical key
    # with ob_ids > 0 produces a non-negative id pointing to the wrong group.
    ob_order = []
    for d in dates:
        if d is not None and d not in ob_order:
            ob_order.append(d)

    for i in range(n):
        if sector[i] is None and dates[i] is not None:
            if ob_order.index(dates[i]) > 0:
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
    if p.get("dropna", True):
        df = df.dropna(subset=keys)
    op = p.get("op", "sum")
    kw = {"observed": p["observed"], "sort": p.get("sort", True), "dropna": p.get("dropna", True)}
    if p.get("api") == "series":
        gb = df["metric"].groupby([df[k] for k in keys], **kw)
        out = getattr(gb, op)()
    else:
        gb = df.groupby(keys, **kw)
        out = gb.size() if op == "size" else getattr(gb["metric"], op)()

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
