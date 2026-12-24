import random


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


def sample(rng: random.Random):
    left = [rng.randint(-4, 8) for _ in range(rng.randint(1, 6))]
    right = [rng.randint(-4, 8) for _ in range(rng.randint(1, 6))]
    op = rng.choice(["add", "sub", "mul", "none", "lhs_add"])
    k = rng.choice([-3, -1, 0, 1, 2, 3])
    cmp_op = rng.choice(["eq", "ne", "lt", "le", "gt", "ge"])
    return {
        "left": left,
        "right": right,
        "op": op,
        "k": k,
        "cmp": cmp_op,
        "cross_filter": rng.random() < 0.4,
        "suffix": rng.choice(["_right", "_r", "_rhs"]),
        "no_opt": rng.random() < 0.15,
    }


def applies(p):
    if p.get("no_opt") or p["op"] not in ("add", "sub", "mul"):
        return False
    op, k, cmp_op = p["op"], p["k"], p.get("cmp", "eq")
    if cmp_op == "ne":
        return False
    if (op in ("add", "sub") and k == 0) or (op == "mul" and k == 1):
        return False
    for a in p["left"]:
        for b in p["right"]:
            if _compare(a, _rhs_value(b, op, k), cmp_op) != _compare(a, b, cmp_op):
                return True
    return False


def workaround(p):
    import polars as pl

    suffix = p.get("suffix", "_right")
    rcol = f"a{suffix}"
    tmp = "__rhs_transformed"
    op, k = p["op"], p["k"]
    cmp_op = p.get("cmp", "eq")

    left = pl.LazyFrame({"a": p["left"]})
    if op == "add":
        right_expr = (pl.col("a") + k).alias(tmp)
    elif op == "mul":
        right_expr = (pl.col("a") * k).alias(tmp)
    elif op == "sub":
        right_expr = (pl.col("a") - k).alias(tmp)
    else:
        right_expr = pl.col("a").alias(tmp)
    right = pl.LazyFrame({"a": p["right"]}).with_columns(right_expr)

    if op == "none":
        lhs, rhs = pl.col("a"), pl.col(rcol)
    elif op == "lhs_add":
        lhs, rhs = pl.col("a") + k, pl.col(rcol)
    else:
        lhs, rhs = pl.col("a"), pl.col(tmp)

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
        q = left.join(right, how="cross", suffix=suffix).filter(cond).drop(tmp)
    else:
        q = left.join_where(right, cond, suffix=suffix).drop(tmp)

    out = q.collect().sort(["a", rcol])
    return [[int(a), int(b)] for a, b in zip(out["a"].to_list(), out[rcol].to_list())]
