"""No-index pivot_table margins re-aggregate already-aggregated cells instead of source rows."""
import math
import statistics


def cases():
    return [
        ("df.pivot_table count 2 cols, group has 2 rows", True,
         {"func": "df.pivot_table", "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "count", "margins": True, "n_cols": 2, "use_index": False}),
        ("pd.pivot_table count 1 col", True,
         {"func": "pd.pivot_table", "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "count", "margins": True, "n_cols": 1, "use_index": False}),
        ("df.pivot_table mean 2 cols unequal subcell sizes", True,
         {"func": "df.pivot_table", "y": [3, 3, 3, 4], "z": [5, 5, 6, 7], "w": [10, 20, 100, 50],
          "aggfunc": "mean", "margins": True, "n_cols": 2, "use_index": False}),
        ("df.pivot_table nunique 2 cols", True,
         {"func": "df.pivot_table", "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "nunique", "margins": True, "n_cols": 2, "use_index": False}),
        ("df.pivot_table std 2 cols drops single-cell All", True,
         {"func": "df.pivot_table", "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "std", "margins": True, "n_cols": 2, "use_index": False}),
        ("explicit index gives correct margins", False,
         {"func": "df.pivot_table", "x": [1, 1, 2], "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "count", "margins": True, "n_cols": 2, "use_index": True}),
        ("margins disabled", False,
         {"func": "df.pivot_table", "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "count", "margins": False, "n_cols": 2, "use_index": False}),
        ("sum margins are associative", False,
         {"func": "df.pivot_table", "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "sum", "margins": True, "n_cols": 2, "use_index": False}),
        ("min margins are associative", False,
         {"func": "df.pivot_table", "y": [3, 3, 3, 4], "z": [5, 5, 6, 7], "w": [10, 20, 100, 50],
          "aggfunc": "min", "margins": True, "n_cols": 2, "use_index": False}),
    ]


def _agg(vals, fn):
    clean = [v for v in vals if v is not None]
    if fn == "count":
        return float(len(clean))
    if fn == "nunique":
        return float(len(set(clean)))
    if not clean:
        return None
    if fn == "sum":
        return float(sum(clean))
    if fn == "mean":
        return float(sum(clean) / len(clean))
    if fn == "median":
        return float(statistics.median(clean))
    if fn == "min":
        return float(min(clean))
    if fn == "max":
        return float(max(clean))
    if fn == "std":
        return float(statistics.stdev(clean)) if len(clean) >= 2 else None
    if fn == "var":
        return float(statistics.variance(clean)) if len(clean) >= 2 else None
    if fn == "sem":
        return float(statistics.stdev(clean) / math.sqrt(len(clean))) if len(clean) >= 2 else None
    raise ValueError("unknown aggfunc: " + str(fn))


def _norm_val(v):
    if v is None:
        return None
    f = float(v)
    return None if math.isnan(f) else round(f, 9)


def _format_table(table):
    return {
        "columns": [str(c) for c in table.columns.tolist()],
        "values": [[_norm_val(v) for v in row] for row in table.values.tolist()],
    }


def observed(p):
    import pandas as pd

    data = {"y": p["y"], "z": p["z"], "w": p["w"]}
    if p.get("use_index"):
        data["x"] = p["x"]
    df = pd.DataFrame(data)
    cols = ["y"] if p.get("n_cols", 2) == 1 else ["y", "z"]
    kw = {
        "columns": cols,
        "values": "w",
        "aggfunc": p.get("aggfunc", "count"),
        "margins": p.get("margins", True),
    }
    if p.get("use_index"):
        kw["index"] = "x"
    table = df.pivot_table(**kw) if p.get("func", "df.pivot_table") == "df.pivot_table" else pd.pivot_table(df, **kw)
    return _format_table(table)


def _cell_agg_is_missing(val):
    return val is None


def expected(p):
    fn = p.get("aggfunc", "count")
    margins = p.get("margins", True)
    n_cols = p.get("n_cols", 2)
    use_index = p.get("use_index", False)
    ys, zs, ws = p["y"], p["z"], p["w"]

    if use_index:
        xs = p["x"]
        row_keys = sorted(set(xs))
        if n_cols == 1:
            col_keys = sorted(set(ys))
            raw_cols = []
            for yk in col_keys:
                col_vals = [_norm_val(_agg([w for x, y, w in zip(xs, ys, ws) if x == rk and y == yk], fn))
                            if any(x == rk and y == yk for x, y in zip(xs, ys)) else None
                            for rk in row_keys]
                if any(v is not None for v in col_vals):
                    raw_cols.append((str(yk), col_vals))
            cols_out = [c for c, _ in raw_cols]
            if margins and raw_cols:
                cols_out.append("All")
            rows_out = []
            for ri, rk in enumerate(row_keys):
                data_row = [cv[ri] for _, cv in raw_cols]
                if not any(v is not None for v in data_row):
                    continue
                if margins and raw_cols:
                    all_vals = [w for x, w in zip(xs, ws) if x == rk]
                    data_row.append(_norm_val(_agg(all_vals, fn)))
                rows_out.append(data_row)
            if margins and raw_cols:
                mrow = []
                for ck_str, _ in raw_cols:
                    yk = int(ck_str)
                    vals = [w for y, w in zip(ys, ws) if y == yk]
                    mrow.append(_norm_val(_agg(vals, fn)))
                mrow.append(_norm_val(_agg(ws, fn)))
                rows_out.append(mrow)
            return {"columns": cols_out, "values": rows_out if raw_cols else []}

        col_keys = sorted(set(zip(ys, zs)))
        raw_cols = []
        for yk, zk in col_keys:
            col_vals = [_norm_val(_agg([w for x, y, z, w in zip(xs, ys, zs, ws) if x == rk and y == yk and z == zk], fn))
                        if any(x == rk and y == yk and z == zk for x, y, z in zip(xs, ys, zs)) else None
                        for rk in row_keys]
            if any(v is not None for v in col_vals):
                raw_cols.append(((yk, zk), col_vals))
        cols_out = [str(k) for k, _ in raw_cols] + (["('All', '')"] if (margins and raw_cols) else [])
        rows_out = []
        for ri, rk in enumerate(row_keys):
            data_row = [cv[ri] for _, cv in raw_cols]
            if not any(v is not None for v in data_row):
                continue
            if margins and raw_cols:
                all_vals = [w for x, w in zip(xs, ws) if x == rk]
                data_row.append(_norm_val(_agg(all_vals, fn)))
            rows_out.append(data_row)
        if margins and raw_cols:
            mrow = []
            for (yk, zk), _ in raw_cols:
                vals = [w for y, z, w in zip(ys, zs, ws) if y == yk and z == zk]
                mrow.append(_norm_val(_agg(vals, fn)))
            mrow.append(_norm_val(_agg(ws, fn)))
            rows_out.append(mrow)
        return {"columns": cols_out, "values": rows_out if raw_cols else []}

    if n_cols == 1:
        y_keys = sorted(set(ys))
        cols_out, row = [], []
        for yk in y_keys:
            vals = [w for y, w in zip(ys, ws) if y == yk]
            v = _norm_val(_agg(vals, fn))
            if v is not None:
                cols_out.append(str(yk))
                row.append(v)
            if margins and v is not None:
                cols_out.append("All")
                row.append(v)
        return {"columns": cols_out, "values": [row]}

    y_keys = sorted(set(ys))
    cols_out, row = [], []
    for yk in y_keys:
        z_keys = sorted({z for y, z in zip(ys, zs) if y == yk})
        has_any = False
        for zk in z_keys:
            vals = [w for y, z, w in zip(ys, zs, ws) if y == yk and z == zk]
            v = _norm_val(_agg(vals, fn))
            if v is not None:
                cols_out.append(str((yk, zk)))
                row.append(v)
                has_any = True
        if margins and has_any:
            all_vals = [w for y, w in zip(ys, ws) if y == yk]
            mv = _norm_val(_agg(all_vals, fn))
            if mv is not None:
                cols_out.append(str((yk, "All")))
                row.append(mv)
    return {"columns": cols_out, "values": [row]}
