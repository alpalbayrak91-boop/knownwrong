"""polars: windowed cum_*/rank/ewm_mean on a scalar literal or aggregation reads uninitialized memory."""
import math


def cases():
    return [
        ("literal cum_sum over interleaved groups", True,
         {"groups": ["a", "a", "a", "b", "b", "a"], "source": "lit", "op": "cum_sum", "value": 1, "dtype": "Int64", "over": True}),
        ("literal cum_prod float over groups", True,
         {"groups": ["x", "y", "x", "x"], "source": "lit", "op": "cum_prod", "value": 2.5, "dtype": "Float64", "over": True}),
        ("aggregated first().cum_sum() over groups", True,
         {"groups": ["a", "a", "b", "b", "a"], "source": "first", "op": "cum_sum", "values": [3, 4, 7, 8, 5], "dtype": "Int64", "over": True}),
        ("literal cum_sum without over", False,
         {"groups": ["x", "y", "x", "x"], "source": "lit", "op": "cum_sum", "value": 2, "dtype": "Int64", "over": False}),
        ("materialized column cum_sum over groups", False,
         {"groups": ["a", "a", "a", "b", "b", "a"], "source": "col", "op": "cum_sum", "values": [1, 1, 1, 1, 1, 1], "dtype": "Int64", "over": True}),
        ("plain aggregated first() over groups without cum_sum", False,
         {"groups": ["a", "a", "b", "b", "a"], "source": "first", "op": "none", "values": [3, 4, 7, 8, 5], "dtype": "Int64", "over": True}),
    ]


def _apply_op(expr, op):
    if op == "none":
        return expr
    if op == "ewm_mean":
        return expr.ewm_mean(alpha=0.5)
    return getattr(expr, op)()


def observed(p):
    import polars as pl

    dtype = getattr(pl, p.get("dtype", "Int64"))
    data = {"group": p["groups"]}
    if p.get("values") is not None:
        data["x"] = pl.Series("x", p["values"], dtype=dtype)
    df = pl.DataFrame(data)

    source = p.get("source", "lit")
    if source == "lit":
        expr = pl.lit(p["value"], dtype=dtype)
    elif source == "first":
        expr = pl.col("x").first()
    elif source == "sum":
        expr = pl.col("x").sum()
    else:
        expr = pl.col("x")

    expr = _apply_op(expr, p.get("op", "cum_sum"))
    if p.get("over", True):
        expr = expr.over("group")
    out = df.with_columns(expr.alias("out"))["out"].to_list()
    return out


def expected(p):
    groups = p["groups"]
    n = len(groups)
    source = p.get("source", "lit")
    op = p.get("op", "cum_sum")

    if source == "lit":
        v = p["value"]
        if op == "cum_count":
            val = 1
        elif op == "rank":
            val = 1.0
        else:
            val = v
        return [val] * n

    vals = p["values"]
    if source in ("first", "sum"):
        if not p.get("over", True):
            agg = vals[0] if source == "first" else sum(vals)
            if op == "cum_count":
                agg = 1
            elif op == "rank":
                agg = 1.0
            return [agg] * n
        per_group = {}
        for g, v in zip(groups, vals):
            if source == "first":
                if g not in per_group:
                    per_group[g] = v
            else:
                per_group[g] = per_group.get(g, 0) + v
        out = []
        for g in groups:
            agg = per_group[g]
            if op == "cum_count":
                agg = 1
            elif op == "rank":
                agg = 1.0
            out.append(agg)
        return out

    def run_seq(seq):
        if op == "none":
            return list(seq)
        if op == "cum_sum":
            s, r = 0, []
            for v in seq:
                s += v
                r.append(s)
            return r
        if op == "cum_prod":
            s, r = 1, []
            for v in seq:
                s *= v
                r.append(s)
            return r
        if op == "cum_min":
            m, r = seq[0], []
            for v in seq:
                m = v if v < m else m
                r.append(m)
            return r
        if op == "cum_max":
            m, r = seq[0], []
            for v in seq:
                m = v if v > m else m
                r.append(m)
            return r
        if op == "cum_count":
            return list(range(1, len(seq) + 1))
        if op == "rank":
            known = sorted(seq)
            return [float(known.index(v) + 1 + (known.count(v) - 1) / 2) for v in seq]
        if op == "ewm_mean":
            a = 0.5
            r = []
            for t in range(len(seq)):
                num = sum(((1 - a) ** (t - k)) * seq[k] for k in range(t + 1))
                den = sum((1 - a) ** (t - k) for k in range(t + 1))
                r.append(num / den)
            return r
        raise ValueError(op)

    if not p.get("over", True):
        return run_seq(vals)
    idxs = {}
    for i, g in enumerate(groups):
        idxs.setdefault(g, []).append(i)
    out = [None] * n
    for g, pos in idxs.items():
        res = run_seq([vals[i] for i in pos])
        for i, v in zip(pos, res):
            out[i] = v
    return out


def same(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
            continue
        if isinstance(x, bool) or isinstance(y, bool):
            if x != y:
                return False
            continue
        if isinstance(x, int) and isinstance(y, int):
            if x != y:
                return False
            continue
        fx, fy = float(x), float(y)
        if math.isnan(fx) or math.isnan(fy):
            if not (math.isnan(fx) and math.isnan(fy)):
                return False
            continue
        if fy == 0.0:
            # Require exact zero so uninitialized subnormal memory garbage fails.
            if fx != 0.0:
                return False
            continue
        if not math.isclose(fx, fy, rel_tol=1e-5, abs_tol=1e-6):
            return False
    return True
