import random


def sample(rng: random.Random):
    n = rng.randint(1, 6)
    scalar = rng.choice(["first", "last", "sum", "max", "lit"])
    order = rng.choice(["scalar_first", "col_first", "col_only"])
    exprs = ["col"] if order == "col_only" else (["scalar", "col"] if order == "scalar_first" else ["col", "scalar"])
    streaming = False if scalar == "lit" else rng.choice([False, False, True])
    return {
        "n": n,
        "exprs": exprs,
        "scalar": scalar,
        "alias_scalar": rng.choice([False, False, True]),
        "two_cols": rng.choice([False, False, True]),
        "streaming": streaming,
        "no_opt": rng.random() < 0.2,
        "direct": rng.random() < 0.1,
    }


def applies(p):
    if p.get("direct") or p.get("no_opt") or p["n"] < 2:
        return False
    if "col" not in p["exprs"] or not any(e in ("first", "scalar") for e in p["exprs"]):
        return False
    if p.get("alias_scalar") or p.get("two_cols"):
        return False
    return True


def workaround(p):
    import polars as pl

    data = {"a": list(range(p["n"]))}
    if p.get("two_cols"):
        data["c"] = list(range(10, 10 + p["n"]))
    lf = pl.LazyFrame(data)
    if p.get("direct"):
        return int(lf.select(pl.len()).collect().item())

    scalar_kind = p.get("scalar", "first")
    exprs = []
    for i, e in enumerate(p["exprs"]):
        if e in ("first", "scalar"):
            if scalar_kind == "first":
                ex = pl.first("a")
            elif scalar_kind == "last":
                ex = pl.last("a")
            elif scalar_kind == "sum":
                ex = pl.sum("a")
            elif scalar_kind == "max":
                ex = pl.max("a")
            else:
                ex = pl.lit(1)
            exprs.append(ex.alias("_scalar_safe"))
        else:
            exprs.append(pl.col("a").alias("b" if i == 0 else f"b{i}"))
    q = lf.select(*exprs)
    kw = {}
    if p.get("streaming"):
        kw["streaming"] = True
    if p.get("no_opt"):
        kw["no_optimization"] = True
    return int(q.select(pl.len()).collect(**kw).item())
