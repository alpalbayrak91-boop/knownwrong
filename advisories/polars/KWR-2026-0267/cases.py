"""polars#22918: lazy sort is dropped before group_by when an order-dependent expr sits inside an order-independent agg."""

import math
import statistics


def cases():
    return [
        (
            "lazy sort, cum_sum().sum(), 2 rows",
            True,
            {"rows": [[0, 1, 0], [10, 0, 0]], "inner": "cum_sum", "outer": "sum"},
        ),
        (
            "lazy sort, cum_prod().sum(), 2 rows",
            True,
            {"rows": [[10, 1, 0], [3, 0, 0]], "inner": "cum_prod", "outer": "sum"},
        ),
        (
            "lazy sort, cum_sum().mean(), 3 rows",
            True,
            {"rows": [[5, 2, 0], [1, 0, 0], [4, 1, 0]], "inner": "cum_sum", "outer": "mean"},
        ),
        (
            "lazy sort, diff().sum(), 3 rows",
            True,
            {"rows": [[5, 2, 0], [1, 0, 0], [4, 1, 0]], "inner": "diff", "outer": "sum"},
        ),
        (
            "lazy sort, cum_sum().sum(), two groups",
            True,
            {"rows": [[3, 1, 0], [7, 0, 0], [2, 3, 1], [8, 2, 1]], "inner": "cum_sum", "outer": "sum"},
        ),
        # Near misses
        (
            "eager sort then lazy, cum_sum().sum()",
            False,
            {"rows": [[0, 1, 0], [10, 0, 0]], "inner": "cum_sum", "outer": "sum", "eager_sort": True},
        ),
        (
            "group_by maintain_order=True, cum_min().mean()",
            True,
            {"rows": [[1, 1, 0], [9, 0, 0]], "inner": "cum_min", "outer": "mean", "maintain_order": True},
        ),
        (
            "lazy sort, plain sum (no inner expr)",
            False,
            {"rows": [[0, 1, 0], [10, 0, 0]], "inner": "none", "outer": "sum"},
        ),
        (
            "lazy sort, cum_sum().sum(), already sorted",
            False,
            {"rows": [[10, 0, 0], [0, 1, 0]], "inner": "cum_sum", "outer": "sum"},
        ),
    ]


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
    result = {}
    for grp, vals in sorted(groups.items()):
        transformed = _apply_inner(vals, inner)
        result[grp] = _apply_outer(transformed, outer)
    return result


def expected(p):
    return _compute(
        p["rows"],
        p.get("inner", "cum_sum"),
        p.get("outer", "sum"),
        sort_rows=True,
        descending=p.get("descending", False),
    )


def observed(p):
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

    engine = p.get("engine", "in-memory")
    out = (
        lf.group_by("grp", maintain_order=p.get("maintain_order", False))
        .agg(expr)
        .sort("grp")
        .collect(engine=engine)
    )
    res = {}
    for g, v in zip(out["grp"].to_list(), out["val"].to_list()):
        res[str(g)] = None if v is None else float(v)
    return res


def same(a, b):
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
