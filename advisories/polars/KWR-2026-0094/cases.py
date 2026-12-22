"""polars join_where drops transformations on the RHS of an equality condition."""


def cases():
    return [
        ("rhs + 1", True, {"left": [1, 2], "right": [1], "op": "add", "k": 1}),
        ("rhs * 2", True, {"left": [2, 4, 6], "right": [1, 2], "op": "mul", "k": 2}),
        ("rhs - 3", True, {"left": [0, 1, 2], "right": [3, 4], "op": "sub", "k": 3}),
        ("bare rhs column", False, {"left": [1, 2], "right": [1, 2], "op": "none", "k": 0}),
        ("lhs transformed instead", False, {"left": [1, 2], "right": [2, 3], "op": "lhs_add", "k": 1}),
        ("rhs + 0 is identity", False, {"left": [1, 2], "right": [1, 2], "op": "add", "k": 0}),
    ]


def _rhs_value(v, op, k):
    if op == "add":
        return v + k
    if op == "mul":
        return v * k
    if op == "sub":
        return v - k
    return v


def observed(p):
    import polars as pl

    left = pl.LazyFrame({"a": p["left"]})
    right = pl.LazyFrame({"a": p["right"]})
    op, k = p["op"], p["k"]
    if op == "none":
        cond = pl.col("a") == pl.col("a_right")
    elif op == "lhs_add":
        cond = (pl.col("a") + k) == pl.col("a_right")
    elif op == "add":
        cond = pl.col("a") == (pl.col("a_right") + k)
    elif op == "mul":
        cond = pl.col("a") == (pl.col("a_right") * k)
    else:
        cond = pl.col("a") == (pl.col("a_right") - k)
    out = left.join_where(right, cond).collect().sort(["a", "a_right"])
    return [[int(a), int(b)] for a, b in zip(out["a"].to_list(), out["a_right"].to_list())]


def expected(p):
    # join_where keeps every (left, right) pair for which the condition expression is true.
    # The condition is a plain equality between the left value and the (possibly transformed)
    # right value, so the correct result is the set of pairs satisfying that equality.
    op, k = p["op"], p["k"]
    pairs = []
    for a in p["left"]:
        for b in p["right"]:
            if op == "none":
                ok = a == b
            elif op == "lhs_add":
                ok = a + k == b
            else:
                ok = a == _rhs_value(b, op, k)
            if ok:
                pairs.append([a, b])
    pairs.sort()
    return pairs
