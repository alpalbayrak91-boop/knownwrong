import math
import random
import statistics


def _apply_inner(values, inner):
    if inner == "none":
        return list(values)
    if inner == "cum_sum":
        out, acc = [], 0
        for v in values:
            acc += v
            out.append(acc)
        return out
    if inner == "cum_prod":
        out, acc = [], 1
        for v in values:
            acc *= v
            out.append(acc)
        return out
    if inner == "cum_min":
        out, acc = [], values[0]
        for v in values:
            acc = min(acc, v)
            out.append(acc)
        return out
    if inner == "cum_max":
        out, acc = [], values[0]
        for v in values:
            acc = max(acc, v)
            out.append(acc)
        return out
    if inner == "diff":
        return [values[i] - values[i - 1] for i in range(1, len(values))]
    if inner == "shift":
        return list(values[:-1])
    if inner == "head":
        return values[:1]
    if inner == "tail":
        return values[-1:]
    raise ValueError(inner)


def _apply_outer(values, outer):
    if outer == "sum":
        return float(sum(values))
    if outer == "min":
        return float(min(values))
    if outer == "mean":
        return float(sum(values) / len(values))
    if outer in ("median", "quantile"):
        return float(statistics.median(values))
    if outer == "std":
        return float(statistics.stdev(values)) if len(values) > 1 else None
    if outer == "var":
        return float(statistics.variance(values)) if len(values) > 1 else None
    raise ValueError(outer)


def _compute(rows, inner, outer, sort_rows, descending=False):
    if sort_rows:
        rows = sorted(rows, key=lambda r: r[1], reverse=descending)
    groups = {}
    for val, _sid, grp in rows:
        groups.setdefault(str(grp), []).append(val)
    return {grp: _apply_outer(_apply_inner(vals, inner), outer) for grp, vals in sorted(groups.items())}


def _same(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        va, vb = a[k], b[k]
        if va is None or vb is None:
            if va != vb:
                return False
        elif not math.isclose(va, vb, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def sample(rng: random.Random):
    n_groups = rng.choice([1, 2])
    rows = []
    next_id = 0
    for g in range(n_groups):
        n_rows = rng.randint(2, 4)
        vals = [rng.randint(1, 9) for _ in range(n_rows)]
        ids = list(range(next_id, next_id + n_rows))
        next_id += n_rows
        rng.shuffle(ids)
        for v, sid in zip(vals, ids):
            rows.append([v, sid, g])
    rng.shuffle(rows)
    return {
        "rows": rows,
        "inner": rng.choice(["cum_sum", "cum_prod", "cum_min", "cum_max", "diff", "shift", "head", "tail", "none"]),
        "outer": rng.choice(["sum", "min", "mean", "median", "quantile", "std", "var"]),
        "eager_sort": rng.random() < 0.25,
        "maintain_order": rng.random() < 0.2,
        "descending": rng.random() < 0.3,
        "engine": rng.choice(["in-memory", "streaming"]),
    }


def applies(p):
    if p.get("eager_sort") or p.get("inner") == "none":
        return False
    sorted_res = _compute(p["rows"], p["inner"], p["outer"], sort_rows=True, descending=p.get("descending", False))
    unsorted_res = _compute(p["rows"], p["inner"], p["outer"], sort_rows=False)
    return not _same(sorted_res, unsorted_res)


def workaround(p):
    import polars as pl

    df = pl.DataFrame({
        "val": [r[0] for r in p["rows"]],
        "id": [r[1] for r in p["rows"]],
        "grp": [r[2] for r in p["rows"]],
    })
    descending = p.get("descending", False)
    if p.get("eager_sort"):
        lf = df.sort("id", descending=descending).lazy()
    else:
        lf = df.lazy().sort("id", descending=descending)

    expr = pl.col("val")
    inner = p.get("inner", "cum_sum")
    if inner == "cum_sum":
        expr = expr.cum_sum()
    elif inner == "cum_prod":
        expr = expr.cum_prod()
    elif inner == "cum_min":
        expr = expr.cum_min()
    elif inner == "cum_max":
        expr = expr.cum_max()
    elif inner == "diff":
        expr = expr.diff()
    elif inner == "shift":
        expr = expr.shift(1)
    elif inner == "head":
        expr = expr.head(1)
    elif inner == "tail":
        expr = expr.tail(1)

    outer = p.get("outer", "sum")
    if outer == "quantile":
        expr = expr.quantile(0.5, interpolation="linear")
    else:
        expr = getattr(expr, outer)()
    out = (
        lf.group_by("grp", maintain_order=p.get("maintain_order", False))
        .agg(expr)
        .sort("grp")
        .collect(no_optimization=True)
    )
    return {str(g): (None if v is None else float(v)) for g, v in zip(out["grp"].to_list(), out["val"].to_list())}
