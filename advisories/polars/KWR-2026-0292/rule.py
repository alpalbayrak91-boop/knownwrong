import random


def sample(rng: random.Random):
    size = rng.randint(1, 6)
    op = rng.choice(["head", "limit", "tail", "slice", "first", "last"])
    offset = 0
    if op == "slice":
        offset = rng.randint(0, size - 1) if rng.random() < 0.7 else -rng.randint(1, size)
        n = rng.randint(1, size + 1)
    elif op in ("first", "last"):
        n = 1
    else:
        n = rng.randint(1, size + 2)
    maintain_order = rng.random() < 0.75
    slice_pushdown = rng.random() < 0.8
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
        start = p["offset"]
        if start < 0:
            start = max(0, size + start)
        kept = max(0, min(size, start + p["n"]) - start)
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
    gb = lf.group_by("a", maintain_order=p["maintain_order"]).map_groups(lambda df: df * 2.0, schema=schema)
    op = p["op"]
    if op == "head":
        query = gb.head(p["n"])
    elif op == "limit":
        query = gb.limit(p["n"])
    elif op == "tail":
        query = gb.tail(p["n"])
    elif op == "slice":
        query = gb.slice(p["offset"], p["n"])
    elif op == "first":
        query = gb.first()
    else:
        query = gb.last()
    out = query.collect(slice_pushdown=False)
    vals = [float(value) for value in out.get_column("a").to_list()]
    return vals if p["maintain_order"] else len(vals)
