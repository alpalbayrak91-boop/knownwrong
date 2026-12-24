import math
import random
import statistics


def sample(rng: random.Random):
    func = rng.choice(["df.pivot_table", "pd.pivot_table"])
    aggfunc = rng.choice(["count", "nunique", "mean", "median", "std", "var", "sum", "min", "max"])
    margins = rng.random() < 0.8
    n_cols = rng.choice([1, 2, 2, 2])
    use_index = rng.random() < 0.15
    pattern = rng.choice([
        # Single z per y with 2-3 rows (triggers count, nunique, std/var)
        ([3, 3, 4], [5, 5, 6], [7, 8, 9]),
        ([3, 3, 3, 4], [5, 5, 5, 6], [7, 8, 9, 10]),
        ([3, 3, 4, 4], [5, 5, 6, 6], [7, 8, 9, 10]),
        # Multiple z per y with unequal counts (triggers count, nunique, mean, median, std, var)
        ([3, 3, 3, 4], [5, 5, 6, 7], [10, 20, 100, 50]),
        ([3, 3, 3, 4, 4], [5, 5, 6, 7, 8], [1, 3, 30, 5, 9]),
        # Single row per group (safe even with non-associative aggfunc)
        ([3, 4], [5, 6], [7, 8]),
        # Two z per y with 1 row each (safe for count/nunique, unsafe for median/std/var? check!)
        ([3, 3, 4], [5, 6, 7], [7, 8, 9]),
    ])
    y, z, w_base = pattern
    # Slightly perturb values so payloads are distinct
    shift = rng.randint(0, 50)
    w = [v + shift for v in w_base]
    payload = {
        "func": func,
        "y": list(y),
        "z": list(z),
        "w": w,
        "aggfunc": aggfunc,
        "margins": margins,
        "n_cols": n_cols,
        "use_index": use_index,
    }
    if use_index:
        payload["x"] = [1 + (i % 2) for i in range(len(y))]
    return payload


def _raw_agg(vals, fn):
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
    return None


def _close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def applies(p):
    # Bug occurs only when index=None, margins=True, and a non-associative aggfunc gives a different
    # margin when applied to the already-aggregated subcells than when applied to raw rows.
    if p.get("use_index") or not p.get("margins"):
        return False
    fn = p["aggfunc"]
    if fn in ("sum", "min", "max"):
        return False
    ys, zs, ws = p["y"], p["z"], p["w"]
    n_cols = p["n_cols"]
    for yk in sorted(set(ys)):
        raw_vals = [w for y, w in zip(ys, ws) if y == yk]
        raw_m = _raw_agg(raw_vals, fn)
        if n_cols == 1:
            cell_v = _raw_agg(raw_vals, fn)
            if cell_v is None:
                continue
            re_m = _raw_agg([cell_v], fn)
        else:
            z_keys = sorted({z for y, z in zip(ys, zs) if y == yk})
            cells = [_raw_agg([w for y, z, w in zip(ys, zs, ws) if y == yk and z == zk], fn) for zk in z_keys]
            cells = [c for c in cells if c is not None]
            if not cells:
                continue
            re_m = _raw_agg(cells, fn)
        if not _close(raw_m, re_m):
            return True
    return False


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"y": p["y"], "z": p["z"], "w": p["w"]})
    fn = p["aggfunc"]
    n_cols = p["n_cols"]
    cols = ["y"] if n_cols == 1 else ["y", "z"]
    base = df.pivot_table(index=None, columns=cols, values="w", aggfunc=fn, margins=False)
    margin = df.groupby("y")["w"].agg(fn)
    out_cols, out_vals = [], []
    for yk in sorted(set(p["y"])):
        if n_cols == 1:
            if yk in base.columns:
                v = float(base[yk].iloc[0])
                mv = float(margin.loc[yk])
                if not math.isnan(v):
                    out_cols.append(str(yk))
                    out_vals.append(round(v, 9))
                    out_cols.append("All")
                    out_vals.append(None if math.isnan(mv) else round(mv, 9))
        else:
            has_any = False
            z_keys = sorted({z for y, z in zip(p["y"], p["z"]) if y == yk})
            for zk in z_keys:
                if (yk, zk) in base.columns:
                    v = float(base[(yk, zk)].iloc[0])
                    if not math.isnan(v):
                        out_cols.append(str((yk, zk)))
                        out_vals.append(round(v, 9))
                        has_any = True
            if has_any:
                mv = float(margin.loc[yk])
                if not math.isnan(mv):
                    out_cols.append(str((yk, "All")))
                    out_vals.append(round(mv, 9))
    return {"columns": out_cols, "values": [out_vals]}
