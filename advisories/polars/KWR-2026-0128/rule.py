import random


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    keep = [rng.choice([True, False]) for _ in range(n)]
    agg = rng.choice(["first", "last", "min", "max", "mean", "median", "bitwise_and", "bitwise_or"])
    op = rng.choice(["max", "min", "n_unique", "unique_len"])
    return {"keep": keep, "agg": agg, "op": op}


def _nulls_at_one_end(keep):
    null_count = sum(not k for k in keep)
    if null_count == 0 or null_count == len(keep):
        return True
    all_start = all(not k for k in keep[:null_count])
    all_end = all(not k for k in keep[-null_count:])
    return all_start or all_end


def applies(p):
    return not _nulls_at_one_end(p["keep"])


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"g": list(range(len(p["keep"]))), "keep": p["keep"]}).with_columns(v=pl.lit(5))
    expr = getattr(pl.col("v").filter("keep"), p["agg"])()
    v = df.group_by("g", maintain_order=True).agg(expr)["v"]
    v = v.gather(pl.int_range(0, len(v), eager=True))
    if p["op"] == "max":
        return v.max()
    if p["op"] == "min":
        return v.min()
    if p["op"] == "n_unique":
        return int(v.n_unique())
    return int(v.unique().len())
