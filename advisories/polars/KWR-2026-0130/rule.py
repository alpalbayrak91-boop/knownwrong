import random


def sample(rng: random.Random):
    how = rng.choice(["inner", "right", "full"])
    order = rng.choice(["left", "left_right", "right"])
    n = rng.choice([2, 3])
    right_k = list(range(n))
    left_k = list(reversed(range(n)))
    w = [10 * (i + 1) for i in range(n)]

    slice_kind = rng.choice(["head", "tail", "slice", "full"])
    if slice_kind == "head":
        sl = ["head", rng.randint(1, n - 1)]
    elif slice_kind == "tail":
        sl = ["tail", rng.randint(1, n - 1)]
    elif slice_kind == "slice":
        off = rng.choice([0, n - 1])
        sl = ["slice", off, 1]
    else:
        sl = ["head", n]

    then = rng.choice(["sort", "sum", "min", "unique", "group_by", "none", "count"])
    return {
        "left": left_k,
        "right": right_k,
        "w": w,
        "how": how,
        "maintain_order": order,
        "slice": sl,
        "then": then,
    }


def applies(p):
    if p["then"] in ("none", "count"):
        return False
    order = p["maintain_order"]
    if order not in ("left", "left_right") and not (p.get("how") == "full" and order == "right"):
        return False
    n = len(p["left"])
    how, *args = p["slice"]
    if how in ("head", "tail"):
        if args[0] <= 0 or args[0] >= n:
            return False
    elif how == "slice":
        off, ln = args
        if ln <= 0 or off >= n or (off == 0 and ln >= n):
            return False
    # For 3-element reversed arrays, slicing just the middle row matches in both orders.
    if n == 3 and how == "slice" and args == [1, 1]:
        return False
    return True


def workaround(p):
    import polars as pl

    left = pl.LazyFrame({"k": p["left"]})
    right = pl.LazyFrame({"k": p["right"], "w": p["w"]})
    q = left.join(right, on="k", how=p.get("how", "inner"), maintain_order=p["maintain_order"])
    how, *args = p["slice"]
    if how == "slice":
        q = q.slice(args[0], args[1])
    else:
        q = getattr(q, how)(args[0])
    then = p["then"]
    if then == "sort":
        q = q.sort("w")
    elif then == "sum":
        q = q.select(pl.col("w").sum())
    elif then == "min":
        q = q.select(pl.col("w").min())
    elif then == "unique":
        q = q.unique()
    elif then == "group_by":
        q = q.group_by("k").agg(pl.col("w").sum())
    elif then == "count":
        q = q.select(pl.len().alias("w"))
    df = q.collect(engine="in-memory", optimizations=pl.QueryOptFlags(slice_pushdown=False))
    out = df["w"].to_list()
    return sorted(out) if then in ("unique", "group_by") else out
