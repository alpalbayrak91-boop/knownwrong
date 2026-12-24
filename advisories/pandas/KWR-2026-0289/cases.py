"""pandas.DataFrame.rank() with na_option='keep' treats +inf (ascending=True) or -inf (ascending=False) as NaN in NumPy
float32/float64 frames, even when no NaN is present."""


def cases():
    inf = float("inf")
    ninf = float("-inf")
    nan = float("nan")
    return [
        ("+inf, -inf and NaN together", True,
         {"cols": {"a": [5.0, 4.0, nan, 5.0, 8.0, 5.0, inf, nan, 6.0, ninf]},
          "dtype": "float64", "method": "average", "ascending": True, "na_option": "keep", "axis": 0, "pct": False}),
        ("+inf alone without NaN", True,
         {"cols": {"a": [1.0, inf, 3.0, 2.0]},
          "dtype": "float64", "method": "average", "ascending": True, "na_option": "keep", "axis": 0, "pct": False}),
        ("ascending=False with -inf and no NaN", True,
         {"cols": {"a": [1.0, ninf, 3.0, 2.0]},
          "dtype": "float64", "method": "min", "ascending": False, "na_option": "keep", "axis": 0, "pct": False}),
        ("float32, axis=1, pct=True with +inf", True,
         {"cols": {"a": [1.0, 2.0], "b": [inf, 3.0], "c": [3.0, 1.0]},
          "dtype": "float32", "method": "first", "ascending": True, "na_option": "keep", "axis": 1, "pct": True}),
        ("finite replacement for +inf, NaN retained", False,
         {"cols": {"a": [1.0, 4.0, nan, 3.0, 2.0]},
          "dtype": "float64", "method": "average", "ascending": True, "na_option": "keep", "axis": 0, "pct": False}),
        ("-inf with ascending=True and NaN retained", False,
         {"cols": {"a": [1.0, ninf, nan, 3.0, 2.0]},
          "dtype": "float64", "method": "average", "ascending": True, "na_option": "keep", "axis": 0, "pct": False}),
        ("na_option='bottom' with +inf and no NaN", False,
         {"cols": {"a": [1.0, inf, 4.0, 3.0, 2.0]},
          "dtype": "float64", "method": "average", "ascending": True, "na_option": "bottom", "axis": 0, "pct": False}),
        ("nullable Float64 with +inf and NaN", False,
         {"cols": {"a": [1.0, inf, nan, 3.0, 2.0]},
          "dtype": "Float64", "method": "average", "ascending": True, "na_option": "keep", "axis": 0, "pct": False}),
    ]


def _rank_vector(values, method, ascending, na_option, pct):
    n_total = len(values)
    is_na = [v != v for v in values]
    n_na = sum(is_na)
    valid = [v for v, na in zip(values, is_na) if not na]
    valid_sorted = sorted(valid, reverse=not ascending)
    distinct = sorted(set(valid), reverse=not ascending)

    seen = {}
    seen_na = 0
    out = []
    for v, na in zip(values, is_na):
        if na:
            if na_option == "keep":
                out.append(None)
                continue
            low = 1 if na_option == "top" else len(valid) + 1
            seen_na += 1
            if method == "average":
                out.append(low + (n_na - 1) / 2.0)
            elif method == "min":
                out.append(float(low))
            elif method == "max":
                out.append(float(low + n_na - 1))
            elif method == "dense":
                out.append(1.0 if na_option == "top" else float(len(distinct) + 1))
            elif method == "first":
                out.append(float(low + seen_na - 1))
            continue
        offset = n_na if na_option == "top" else 0
        low = valid_sorted.index(v) + 1 + offset
        cnt = valid_sorted.count(v)
        seen[v] = seen.get(v, 0) + 1
        if method == "average":
            r = low + (cnt - 1) / 2.0
        elif method == "min":
            r = float(low)
        elif method == "max":
            r = float(low + cnt - 1)
        elif method == "dense":
            r = float(distinct.index(v) + 1 + (1 if na_option == "top" and n_na > 0 else 0))
        elif method == "first":
            r = float(low + seen[v] - 1)
        out.append(r)

    if pct:
        if method == "dense":
            denom = float(len(distinct) + (1 if na_option in ("top", "bottom") and n_na > 0 else 0))
        else:
            denom = float(n_total if na_option in ("top", "bottom") else len(valid))
        out = [None if r is None else r / denom for r in out]
    return out


def expected(p):
    cols = p["cols"]
    names = list(cols.keys())
    if p["axis"] == 0:
        return {
            name: _rank_vector(cols[name], p["method"], p["ascending"], p["na_option"], p["pct"])
            for name in names
        }
    nrows = len(cols[names[0]])
    rows_out = [
        _rank_vector([cols[name][i] for name in names], p["method"], p["ascending"], p["na_option"], p["pct"])
        for i in range(nrows)
    ]
    return {name: [rows_out[i][j] for i in range(nrows)] for j, name in enumerate(names)}


def observed(p):
    import pandas as pd
    df = pd.DataFrame({k: pd.Series(v, dtype=p["dtype"]) for k, v in p["cols"].items()})
    ranked = df.rank(
        axis=p["axis"],
        method=p["method"],
        ascending=p["ascending"],
        na_option=p["na_option"],
        pct=p["pct"],
    )
    return {
        c: [None if pd.isna(v) else float(v) for v in ranked[c].tolist()]
        for c in ranked.columns
    }


def same(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        if len(a[k]) != len(b[k]):
            return False
        for x, y in zip(a[k], b[k]):
            if x is None or y is None:
                if x is not y:
                    return False
            elif abs(x - y) > 1e-6 * max(1.0, abs(x), abs(y)):
                return False
    return True
