"""Multi-key groupby(observed=False, dropna=True) combining Categorical and non-Categorical
keys assigns rows with missing keys to an unrelated group, corrupting aggregates."""
import itertools


def cases():
    return [
        ("two keys, NaN in categorical (second date), observed=False", True,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": True,
          "op": "sum", "api": "df"}),
        ("three keys, NaN in categorical, observed=False", True,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": True,
          "op": "sum", "api": "df",
          "extra": ["x", "x", "x", "x", "x"]}),
        ("NaN in first categorical key, Series.groupby mean", True,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": True,
          "op": "mean", "api": "series", "nan_first": True}),
        ("NaN in non-categorical key only, observed=False", True,
         {"dates": ["d1", "d1", "d2", "d2", None],
          "sector": [1, 2, 1, 2, 1],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": True,
          "op": "sum", "api": "df"}),
        ("same data, observed=True", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": True, "sort": True, "dropna": True,
          "op": "sum", "api": "df"}),
        ("same data, dropna=False", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": False,
          "op": "sum", "api": "df"}),
        ("no NaN in categorical or non-categorical key, observed=False", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, 1],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": True,
          "op": "sum", "api": "df"}),
        ("single categorical key, NaN, observed=False", False,
         {"dates": ["d1", "d1", "d2", "d2", "d2"],
          "sector": [1, 2, 1, 2, None],
          "metric": [10.0, 5.0, 12.0, 20.0, 8.0],
          "categories": [1, 2],
          "observed": False, "sort": True, "dropna": True,
          "op": "sum", "api": "df", "single_key": True}),
    ]


def _keys_for(p):
    if p.get("single_key"):
        return ["sector"]
    if p.get("nan_first"):
        return ["sector", "dates"]
    if "extra" in p:
        return ["dates", "sector", "extra"]
    return ["dates", "sector"]


def _norm_key(k):
    def _one(x):
        if x is None or (isinstance(x, float) and x != x):
            return "NA"
        if isinstance(x, float) and x.is_integer():
            return str(int(x))
        return str(x)
    if isinstance(k, tuple):
        return tuple(_one(x) for x in k)
    return _one(k)


def observed(p):
    import pandas as pd

    keys = _keys_for(p)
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
    kw = {"observed": p["observed"], "sort": p.get("sort", True), "dropna": p.get("dropna", True)}
    if p.get("api") == "series":
        gb = df["metric"].groupby([df[k] for k in keys], **kw)
        out = getattr(gb, op)()
    else:
        gb = df.groupby(keys, **kw)
        out = gb.size() if op == "size" else getattr(gb["metric"], op)()
    return sorted([[str(_norm_key(k)), None if pd.isna(v) else float(v)] for k, v in out.items()])


def expected(p):
    keys = _keys_for(p)
    dropna = p.get("dropna", True)
    op = p.get("op", "sum")
    rows = []
    for i in range(len(p["metric"])):
        row = {"dates": p["dates"][i], "sector": p["sector"][i], "metric": p["metric"][i]}
        if "extra" in p:
            row["extra"] = p["extra"][i]
        rows.append(row)

    cat_names = {"sector"} | ({"dates"} if p.get("date_cat") else set())
    cat_keys = [k for k in keys if k in cat_names]
    noncat_keys = [k for k in keys if k not in cat_names]

    def cat_values(name):
        if name == "sector":
            vals = list(p["categories"])
            if not dropna and any(r["sector"] is None for r in rows):
                vals.append(None)
            return vals
        seen = []
        for r in rows:
            v = r[name]
            if dropna and v is None:
                continue
            if v not in seen:
                seen.append(v)
        return seen

    if noncat_keys:
        obs_noncat = []
        for r in rows:
            tup = tuple(r[k] for k in noncat_keys)
            if dropna and any(v is None for v in tup):
                continue
            if tup not in obs_noncat:
                obs_noncat.append(tup)
    else:
        obs_noncat = [()]

    cat_combos = list(itertools.product(*[cat_values(k) for k in cat_keys])) if cat_keys else [()]
    combos = []
    for nc in obs_noncat:
        for cc in cat_combos:
            nc_map = dict(zip(noncat_keys, nc))
            cc_map = dict(zip(cat_keys, cc))
            combos.append(tuple(cc_map[k] if k in cat_names else nc_map[k] for k in keys))

    result = []
    for combo in combos:
        vals = [r["metric"] for r in rows if all(r[k] == v for k, v in zip(keys, combo))]
        if p["observed"] and not vals:
            continue
        if op == "sum":
            agg = float(sum(vals))
        elif op == "size" or op == "count":
            agg = float(len(vals))
        elif op == "mean":
            agg = None if not vals else float(sum(vals) / len(vals))
        elif op == "max":
            agg = None if not vals else float(max(vals))
        elif op == "last":
            agg = None if not vals else float(vals[-1])
        else:
            raise ValueError(op)
        label = combo[0] if len(combo) == 1 else combo
        result.append([str(_norm_key(label)), agg])
    return sorted(result)


def same(a, b):
    da = {k: v for k, v in a}
    db = {k: v for k, v in b}
    if set(da) != set(db):
        return False
    for k in da:
        va, vb = da[k], db[k]
        if va is None or vb is None:
            if va is not vb:
                return False
        elif abs(va - vb) >= 1e-9:
            return False
    return True
