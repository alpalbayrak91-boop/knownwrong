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
    if cmp_op == "lt":
        return a < b
    if cmp_op == "le":
        return a <= b
    if cmp_op == "gt":
        return a > b
    return a >= b


def sample(rng: random.Random):
    left = [rng.randint(-2, 6) for _ in range(rng.randint(1, 4))]
    right = [rng.randint(-2, 6) for _ in range(rng.randint(1, 4))]
    op = rng.choice(["add", "sub", "mul", "none", "lhs_add"])
    k = rng.choice([0, 1, 2, 3]) if op in ("add", "sub", "lhs_add") else rng.choice([1, 2, 3])
    cmp_op = rng.choice(["eq", "lt", "le", "gt", "ge"])
    return {
        "left": left,
        "right": right,
        "op": op,
        "k": k,
        "cmp": cmp_op,
        "cross_filter": rng.random() < 0.35,
        "suffix": rng.choice(["_right", "_r"]),
        "no_opt": rng.random() < 0.15,
    }


def applies(p):
    if p.get("no_opt") or p["op"] not in ("add", "sub", "mul"):
        return False
    op, k, cmp_op = p["op"], p["k"], p.get("cmp", "eq")
    if (op in ("add", "sub") and k == 0) or (op == "mul" and k == 1):
        return False
    # Check whether dropping the transform changes at least one matching pair.
    for a in p["left"]:
        for b in p["right"]:
            if _compare(a, _rhs_value(b, op, k), cmp_op) != _compare(a, b, cmp_op):
                return True
    return False


def workaround(p):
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

    out = q.collect(no_optimization=True).sort(["a", rcol])
    return [[int(a), int(b)] for a, b in zip(out["a"].to_list(), out[rcol].to_list())]
