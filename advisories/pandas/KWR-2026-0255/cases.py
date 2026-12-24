"""DataFrameGroupBy.describe and SeriesGroupBy.describe drop or describe in-axis grouping columns when as_index=False."""


def cases():
    return [
        ("as_index=False, single numeric key", True,
         {"rows": [[1, 2.0], [1, 4.0], [3, 6.0]], "keys": ["A"], "vals": ["B"], "as_index": False, "select": None, "external": False}),
        ("as_index=False, single string key", True,
         {"rows": [["x", 2.0], ["x", 4.0], ["y", 6.0]], "keys": ["A"], "vals": ["B"], "as_index": False, "select": None, "external": False}),
        ("as_index=False, two mixed keys", True,
         {"rows": [["x", 10, 2.0], ["x", 10, 4.0], ["y", 20, 6.0]], "keys": ["A", "C"], "vals": ["B"], "as_index": False, "select": None, "external": False}),
        ("as_index=False, selected value column list", True,
         {"rows": [[1, 2.0], [1, 4.0], [3, 6.0]], "keys": ["A"], "vals": ["B"], "as_index": False, "select": ["B"], "external": False}),
        ("as_index=False, SeriesGroupBy single column", True,
         {"rows": [[1, 2.0], [1, 4.0], [3, 6.0]], "keys": ["A"], "vals": ["B"], "as_index": False, "select": "B", "external": False}),
        ("as_index=True, single numeric key", False,
         {"rows": [[1, 2.0], [1, 4.0], [3, 6.0]], "keys": ["A"], "vals": ["B"], "as_index": True, "select": None, "external": False}),
        ("as_index=True, single string key", False,
         {"rows": [["x", 2.0], ["x", 4.0], ["y", 6.0]], "keys": ["A"], "vals": ["B"], "as_index": True, "select": None, "external": False}),
        ("as_index=False, external Series grouper", False,
         {"rows": [[1, 2.0], [1, 4.0], [3, 6.0]], "keys": ["A"], "vals": ["B"], "as_index": False, "select": None, "external": True}),
    ]


def observed(p):
    import pandas as pd

    keys, vals = p["keys"], p["vals"]
    df = pd.DataFrame(p["rows"], columns=keys + vals)
    if p.get("external"):
        gb = df[vals].groupby(df[keys[0]], as_index=p["as_index"])
    else:
        by = keys[0] if len(keys) == 1 else keys
        gb = df.groupby(by, as_index=p["as_index"])
    sel = p.get("select")
    if sel is not None:
        gb = gb[sel]
    out = gb.describe()
    if isinstance(out, pd.Series):
        return {"columns": ["__series__"], "values": [[v] for v in out.to_numpy().tolist()]}
    if isinstance(sel, str):
        columns = [str(col) for col in out.columns]
    else:
        columns = [str(col[0]) if isinstance(col, tuple) else str(col) for col in out.columns]
    return {"columns": columns, "values": out.to_numpy().tolist()}


def _stats(values):
    xs = sorted(values)
    n = len(xs)
    mean = sum(xs) / n
    std = float("nan") if n == 1 else (sum((x - mean) ** 2 for x in xs) / (n - 1)) ** 0.5

    def quantile(frac):
        pos = frac * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])

    return [float(n), mean, std, xs[0], quantile(0.25), quantile(0.5), quantile(0.75), xs[-1]]


def expected(p):
    keys, vals = p["keys"], p["vals"]
    nk = len(keys)
    sel = p.get("select")
    if isinstance(sel, str):
        active_vals = [sel]
    elif sel:
        active_vals = sel
    else:
        active_vals = vals
    val_idxs = [vals.index(v) for v in active_vals]
    groups = {}
    for row in p["rows"]:
        gkey = tuple(row[:nk])
        groups.setdefault(gkey, [[] for _ in active_vals])
        for j, vi in enumerate(val_idxs):
            groups[gkey][j].append(row[nk + vi])

    sorted_keys = sorted(groups)
    if isinstance(sel, str):
        stat_names = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        described_columns = stat_names
    else:
        described_columns = [c for c in active_vals for _ in range(8)]
    include_keys = (not p["as_index"]) and (not p.get("external"))
    if not include_keys:
        return {
            "columns": described_columns,
            "values": [[x for col_vals in groups[k] for x in _stats(col_vals)] for k in sorted_keys],
        }
    return {
        "columns": keys + described_columns,
        "values": [list(k) + [x for col_vals in groups[k] for x in _stats(col_vals)] for k in sorted_keys],
    }


def same(a, b):
    if a["columns"] != b["columns"]:
        return False
    rows_a, rows_b = a["values"], b["values"]
    if len(rows_a) != len(rows_b):
        return False
    for row_a, row_b in zip(rows_a, rows_b):
        if len(row_a) != len(row_b):
            return False
        for x, y in zip(row_a, row_b):
            if isinstance(x, str) or isinstance(y, str):
                if x != y:
                    return False
            else:
                x_nan = x != x
                y_nan = y != y
                if x_nan or y_nan:
                    if x_nan != y_nan:
                        return False
                elif abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)):
                    return False
    return True
