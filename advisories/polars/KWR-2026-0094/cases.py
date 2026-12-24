"""polars join_where / cross+filter drops transformations on suffixed RHS columns."""


def cases():
    return [
        ("rhs + 1, equality", True,
         {"left": [1, 2], "right": [1], "op": "add", "k": 1, "cmp": "eq"}),
        ("rhs * 2, equality", True,
         {"left": [2, 4, 6], "right": [1, 2], "op": "mul", "k": 2, "cmp": "eq"}),
        ("rhs - 3, inequality <", True,
         {"left": [0, 1, 2], "right": [3, 4], "op": "sub", "k": 3, "cmp": "lt"}),
        ("cross join + filter, rhs + 1", True,
         {"left": [1, 2], "right": [1], "op": "add", "k": 1, "cmp": "eq", "cross_filter": True}),
        ("custom suffix '_r', rhs + 1", True,
         {"left": [1, 2], "right": [1], "op": "add", "k": 1, "cmp": "eq", "suffix": "_r"}),
        ("bare rhs column", False,
         {"left": [1, 2], "right": [1, 2], "op": "none", "k": 0, "cmp": "eq"}),
        ("inequality != is not lowered to equijoin/IEJoin", False,
         {"left": [1, 2], "right": [1], "op": "add", "k": 1, "cmp": "ne"}),
        ("lhs transformed instead", False,
         {"left": [1, 2], "right": [2, 3], "op": "lhs_add", "k": 1, "cmp": "eq"}),
        ("rhs + 0 is identity", False,
         {"left": [1, 2], "right": [1, 2], "op": "add", "k": 0, "cmp": "eq"}),
        ("no_optimization=True", False,
         {"left": [1, 2], "right": [1], "op": "add", "k": 1, "cmp": "eq", "no_opt": True}),
    ]


def _rhs_value(v, op, k):
    if op == "add":
        return v + k
    if op == "mul":
        return v * k
    if op == "sub":
        return v - k
    return v


def _compare(a, b, cmp_op):
    if cmp_op == "eq":
        return a == b
    if cmp_op == "ne":
        return a != b
    if cmp_op == "lt":
        return a < b
    if cmp_op == "le":
        return a <= b
    if cmp_op == "gt":
        return a > b
    return a >= b


def observed(p):
    import polars as pl

    suffix = p.get("suffix", "_right")
    rcol = f"a{suffix}"
    left = pl.LazyFrame({"a": p["left"]})
    right = pl.LazyFrame({"a": p["right"]})
    op, k = p["op"], p["k"]
    cmp_op = p.get("cmp", "eq")

    if op == "none":
        lhs, rhs = pl.col("a"), pl.col(rcol)
    elif op == "lhs_add":
        lhs, rhs = pl.col("a") + k, pl.col(rcol)
    elif op == "add":
        lhs, rhs = pl.col("a"), pl.col(rcol) + k
    elif op == "mul":
        lhs, rhs = pl.col("a"), pl.col(rcol) * k
    else:
        lhs, rhs = pl.col("a"), pl.col(rcol) - k

    if cmp_op == "eq":
        cond = lhs == rhs
    elif cmp_op == "ne":
        cond = lhs != rhs
    elif cmp_op == "lt":
        cond = lhs < rhs
    elif cmp_op == "le":
        cond = lhs <= rhs
    elif cmp_op == "gt":
        cond = lhs > rhs
    else:
        cond = lhs >= rhs

    if p.get("cross_filter"):
        q = left.join(right, how="cross", suffix=suffix).filter(cond)
    else:
        q = left.join_where(right, cond, suffix=suffix)

    kw = {}
    if p.get("no_opt"):
        kw["no_optimization"] = True
    out = q.collect(**kw).sort(["a", rcol])
    return [[int(a), int(b)] for a, b in zip(out["a"].to_list(), out[rcol].to_list())]


def expected(p):
    op, k = p["op"], p["k"]
    cmp_op = p.get("cmp", "eq")
    pairs = []
    for a in p["left"]:
        for b in p["right"]:
            if op == "none":
                ok = _compare(a, b, cmp_op)
            elif op == "lhs_add":
                ok = _compare(a + k, b, cmp_op)
            else:
                ok = _compare(a, _rhs_value(b, op, k), cmp_op)
            if ok:
                pairs.append([a, b])
    pairs.sort()
    return pairs
