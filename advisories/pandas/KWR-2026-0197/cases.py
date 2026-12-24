"""GroupBy.rank on nullable masked dtypes ignores na_option='top'/'bottom' and returns NA."""


def cases():
    return [
        ("Series Float64, na_option bottom", True,
         {"target": "series", "g": [1, 1, 1, 2], "values": [None, 2.0, 1.0, 3.0],
          "dtype": "Float64", "method": "average", "na_option": "bottom", "ascending": True, "pct": False}),
        ("DataFrame Int64, na_option top", True,
         {"target": "frame", "g": [1, 1, 2, 2], "values": [None, 5, 3, None],
          "dtype": "Int64", "method": "min", "na_option": "top", "ascending": False, "pct": False}),
        ("Series boolean, na_option bottom, pct=True", True,
         {"target": "series", "g": [1, 1, 1], "values": [True, None, False],
          "dtype": "boolean", "method": "dense", "na_option": "bottom", "ascending": True, "pct": True}),
        ("Float64, na_option keep (NA is correct)", False,
         {"target": "series", "g": [1, 1, 1], "values": [None, 2.0, 1.0],
          "dtype": "Float64", "method": "min", "na_option": "keep", "ascending": True, "pct": False}),
        ("NumPy float64, na_option bottom", False,
         {"target": "series", "g": [1, 1, 1], "values": [None, 2.0, 1.0],
          "dtype": "float64", "method": "average", "na_option": "bottom", "ascending": True, "pct": False}),
        ("Float64 without missing values, na_option bottom", False,
         {"target": "frame", "g": [1, 1, 2], "values": [2.0, 1.0, 3.0],
          "dtype": "Float64", "method": "max", "na_option": "bottom", "ascending": True, "pct": False}),
    ]


def observed(p):
    import pandas as pd

    s = pd.Series(p["values"], dtype=p["dtype"])
    df = pd.DataFrame({"g": p["g"], "x": s})
    gb = df.groupby("g")
    target = gb["x"] if p.get("target", "series") == "series" else gb
    res = target.rank(
        method=p.get("method", "average"),
        na_option=p["na_option"],
        ascending=p.get("ascending", True),
        pct=p.get("pct", False),
    )
    vals = res["x"].tolist() if p.get("target", "series") == "frame" else res.tolist()
    return ["NA" if pd.isna(v) else float(v) for v in vals]


def _rank_group(vals, method, na_option, ascending, pct):
    n = len(vals)
    non_na = [float(v) for v in vals if v is not None]
    na_count = n - len(non_na)
    sorted_non_na = sorted(non_na, reverse=not ascending)
    distinct_non_na = sorted(set(non_na), reverse=not ascending)
    # Build combined ordered list of keys (0=NA_top, 1=val, 2=NA_bottom)
    def key_of(v):
        if v is None:
            return (0, 0.0) if na_option == "top" else (2, 0.0)
        return (1, float(v) if ascending else -float(v))

    if na_option == "keep":
        active = sorted_non_na
        distinct = distinct_non_na
        seen = {}
        out = []
        denom = float(len(distinct) if method == "dense" else len(active))
        for v in vals:
            if v is None:
                out.append("NA")
                continue
            fv = float(v)
            low = active.index(fv) + 1
            cnt = active.count(fv)
            seen[fv] = seen.get(fv, 0) + 1
            r = float({"average": low + (cnt - 1) / 2.0, "min": low, "max": low + cnt - 1,
                       "dense": distinct.index(fv) + 1, "first": low + seen[fv] - 1}[method])
            out.append(r / denom if pct else r)
        return out

    keys = [key_of(v) for v in vals]
    sorted_keys = sorted(keys)
    distinct_keys = sorted(set(keys))
    seen = {}
    out = []
    denom = float(len(distinct_keys) if method == "dense" else len(sorted_keys))
    for k in keys:
        low = sorted_keys.index(k) + 1
        cnt = sorted_keys.count(k)
        seen[k] = seen.get(k, 0) + 1
        r = float({"average": low + (cnt - 1) / 2.0, "min": low, "max": low + cnt - 1,
                   "dense": distinct_keys.index(k) + 1, "first": low + seen[k] - 1}[method])
        out.append(r / denom if pct else r)
    return out


def expected(p):
    g, vals = p["g"], p["values"]
    out = [None] * len(vals)
    for grp in set(g):
        pos = [i for i, k in enumerate(g) if k == grp]
        sub = [vals[i] for i in pos]
        ranks = _rank_group(
            sub,
            p.get("method", "average"),
            p["na_option"],
            p.get("ascending", True),
            p.get("pct", False),
        )
        for i, r in zip(pos, ranks):
            out[i] = r
    return out
