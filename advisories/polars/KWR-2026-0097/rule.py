import random


def sample(rng: random.Random):
    n = rng.randint(1, 6)
    if rng.random() < 0.25:
        a = [rng.choice(["x", "y", "z", "w"]) for _ in range(n)]
        sl = rng.choice(["first", "last", "head", "tail", "slice"])
    else:
        a = [rng.randint(-10, 50) for _ in range(n)]
        sl = rng.choice(["first", "last", "head", "tail", "slice", "max"])
    k = rng.randint(1, n + 1)
    if sl == "slice":
        if rng.random() < 0.3:
            offset = -rng.randint(1, n)
            k = rng.randint(1, n)
        else:
            offset = rng.randint(0, max(0, n - 1))
            if offset + k > n:
                k = n - offset
    else:
        offset = 0
    extra_choices = [None, None, "lit", "max", "col"] if sl in ("first", "last", "max") else [None, None, "lit", "max"]
    return {
        "a": a,
        "slice": sl,
        "k": k,
        "offset": offset,
        "extra": rng.choice(extra_choices),
        "len_op": rng.choice(["len", "len", "cast", "count"]),
        "engine": rng.choice(["in-memory", "in-memory", "streaming"]),
        "container": rng.choice(["lazyframe", "lazyframe", "lazyframe", "dataframe"]),
        "slice_pushdown": rng.choice([True, True, True, False]),
    }


def applies(p):
    if p.get("container") == "dataframe" or p.get("slice_pushdown") is False:
        return False
    if p.get("extra") not in (None, "lit"):
        return False
    sl = p["slice"]
    if sl == "max":
        return False
    n = len(p["a"])
    if sl in ("first", "last"):
        eff = 1
    elif sl in ("head", "tail"):
        eff = min(p["k"], n)
    else:
        off = p.get("offset", 0)
        if off < 0:
            start = max(0, n + off)
            end = min(n, n + off + p["k"])
            eff = max(0, end - start)
        else:
            eff = max(0, min(n, off + p["k"]) - off)
    return 0 < eff < n


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"a": p["a"]})
    col = pl.col("a")
    kind = p["slice"]
    if kind == "first":
        s = col.first()
    elif kind == "last":
        s = col.last()
    elif kind == "head":
        s = col.head(p["k"])
    elif kind == "tail":
        s = col.tail(p["k"])
    elif kind == "slice":
        s = col.slice(p.get("offset", 0), p["k"])
    else:
        s = col.max()
    exprs = {"s": s}
    extra = p.get("extra")
    if extra == "max":
        exprs["m"] = col.max()
    elif extra == "col":
        exprs["c"] = col
    elif extra == "lit":
        exprs["lit"] = pl.lit(99)
    len_op = p.get("len_op", "len")
    if len_op == "cast":
        exprs["n"] = pl.len().cast(pl.Int64)
    elif len_op == "count":
        exprs["n"] = pl.count()
    else:
        exprs["n"] = pl.len()
    out = df.lazy().select(**exprs).collect(
        engine=p.get("engine", "in-memory"),
        optimizations=pl.QueryOptFlags(slice_pushdown=False),
    ).to_dicts()[0]
    return {"s": out["s"], "n": int(out["n"])}
