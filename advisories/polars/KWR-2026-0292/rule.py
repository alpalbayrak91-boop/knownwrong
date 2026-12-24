import random


def _slice_kept(total, offset, length):
    if offset >= 0:
        start = min(total, offset)
        end = min(total, offset + length)
    else:
        raw = total + offset
        if raw < 0:
            start = 0
            end = min(total, max(0, length + raw))
        else:
            start = raw
            end = min(total, raw + length)
    return max(0, end - start)


def sample(rng: random.Random):
    size = rng.randint(1, 12)
    op = rng.choice(["head", "limit", "tail", "slice", "first", "last"])
    maintain_order = rng.choice([True, False])
    slice_pushdown = rng.random() < 0.8

    if op in ("first", "last"):
        n, offset = 1, 0
    elif op in ("head", "limit", "tail"):
        n, offset = rng.randint(1, size + 3), 0
    else:
        mode = rng.choice(["pos", "neg_in", "neg_overshoot", "full"])
        if mode == "pos":
            offset = rng.randint(0, size - 1)
            n = rng.randint(1, size + 2)
        elif mode == "neg_in":
            offset = -rng.randint(1, size)
            n = rng.randint(1, size + 2)
        elif mode == "neg_overshoot":
            overshoot = rng.randint(1, 3)
            offset = -(size + overshoot)
            n = overshoot + rng.randint(1, size + 1)
        else:
            offset = 0
            n = rng.randint(size, size + 3)

    return {
        "size": size,
        "op": op,
        "n": n,
        "offset": offset,
        "maintain_order": maintain_order,
        "slice_pushdown": slice_pushdown,
    }


def applies(p):
    if not p["slice_pushdown"]:
        return False
    size = p["size"]
    op = p["op"]
    if op in ("head", "limit", "tail"):
        kept = min(size, p["n"])
    elif op == "slice":
        kept = _slice_kept(size, p["offset"], p["n"])
    else:
        kept = min(size, 1)
    return 0 < kept < size


def workaround(p):
    import polars as pl

    size = p["size"]
    schema = {"a": pl.Float64, "b": pl.Float64}
    lf = pl.LazyFrame(
        data={
            "a": [float(i) for i in range(1, size + 1)],
            "b": [100.0 - 10.0 * i for i in range(1, size + 1)],
        },
        schema=schema,
    )
    df_mapped = lf.group_by("a", maintain_order=p["maintain_order"]).map_groups(lambda df: df * 2.0, schema=schema).collect()
    op = p["op"]
    if op == "head":
        out = df_mapped.head(p["n"])
    elif op == "limit":
        out = df_mapped.limit(p["n"])
    elif op == "tail":
        out = df_mapped.tail(p["n"])
    elif op == "slice":
        out = df_mapped.slice(p["offset"], p["n"])
    elif op == "first":
        out = df_mapped.head(1)
    else:
        out = df_mapped.tail(1)
    vals = [float(value) for value in out.get_column("a").to_list()]
    return vals if p["maintain_order"] else len(vals)
