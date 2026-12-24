"""Rule for KWR-2026-0269: grouped arg_min/arg_max on Binary and String columns."""


def applies(p):
    dtype = p["dtype"]
    vals = p["val"]
    if len(vals) <= 1:
        return False
    if dtype == "Binary":
        return any(v is not None for v in vals)
    if dtype != "String":
        return False

    groups = {}
    for i, k in enumerate(p["key"]):
        groups.setdefault(k, []).append(i)

    single_non_null = [
        idxs[0] for idxs in groups.values()
        if len(idxs) == 1 and vals[idxs[0]] is not None
    ]
    if not single_non_null:
        return False
    if p["op"] == "arg_max":
        return any(idx > 0 for idx in single_non_null)
    return any(v is None for v in vals)


def workaround(p):
    import polars as pl

    vals = p["val"]
    dtype = p["dtype"]
    if dtype == "Binary":
        vals = [None if v is None else v.encode("latin-1") for v in vals]
        val = pl.Series("val", vals, dtype=pl.Binary)
    elif dtype == "String":
        val = pl.Series("val", vals, dtype=pl.String)
    else:
        val = pl.Series("val", vals, dtype=pl.Int64)

    df = pl.DataFrame({"key": p["key"], "val": val})
    ext = pl.col("val").max() if p["op"] == "arg_max" else pl.col("val").min()
    agg = pl.int_range(pl.len()).filter(pl.col("val") == ext).first().alias("val")
    result = df.group_by("key", maintain_order=True).agg(agg)
    return [None if v is None else int(v) for v in result["val"].to_list()]


def sample(rng):
    dtype = rng.choice(["Binary", "String", "String", "Int64"])
    op = rng.choice(["arg_min", "arg_max"])
    n_groups = rng.randint(1, 5)
    key_pool = [f"k{i}" for i in range(n_groups)]
    if rng.random() < 0.15:
        key_pool.append(None)
    n = rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 10])
    keys = [rng.choice(key_pool) for _ in range(n)]

    null_prob = rng.choice([0.0, 0.25, 0.5, 1.0])
    if dtype in ("Binary", "String"):
        alphabet = ["", "a", "b", "c", "d", "x", "y", "z"]
        vals = [
            None if rng.random() < null_prob else rng.choice(alphabet)
            for _ in range(n)
        ]
    else:
        vals = [
            None if rng.random() < null_prob else rng.randint(-10, 10)
            for _ in range(n)
        ]
    return {"key": keys, "val": vals, "op": op, "dtype": dtype}
