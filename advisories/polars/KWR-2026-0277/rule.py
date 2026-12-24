import random


def sample(rng: random.Random):
    n_rows = rng.choice([2, 3, 4])
    width = rng.choice([1, 2, 3])
    pool = rng.sample(range(1, 100), n_rows * width)
    rows = [pool[i * width:(i + 1) * width] for i in range(n_rows)]
    offset = rng.randint(0, n_rows - 1)
    max_len = n_rows - offset
    length = rng.choice([1, min(2, max_len)])
    method = rng.choice(["eval", "agg"])
    expr = rng.choice(["first", "last", "sum", "max", "add1"])
    if method == "agg" and expr == "add1":
        expr = rng.choice(["first", "last", "sum", "max"])
    return {
        "rows": rows,
        "slice_offset": offset,
        "slice_length": length,
        "position": rng.choice(["after", "before"]),
        "rechunk": rng.random() < 0.25,
        "single": rng.random() < 0.2,
        "seq": rng.choice([True, False]),
        "method": method,
        "expr": expr,
    }


def applies(p):
    if p["single"] or p["rechunk"] or p["expr"] == "add1":
        return False
    total = len(p["rows"]) + p["slice_length"]
    if not (p["seq"] or total <= 4):
        return False
    return (p["slice_offset"] > 0) or (
        p["position"] == "before" and p["slice_length"] < len(p["rows"])
    )


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"list": p["rows"]})
    sl = df.slice(p["slice_offset"], p["slice_length"])
    if p["single"]:
        df = sl
    elif p["position"] == "before":
        df = pl.concat([sl, df], rechunk=p["rechunk"])
    else:
        df = pl.concat([df, sl], rechunk=p["rechunk"])

    df = df.rechunk()
    e = pl.element()
    name = p["expr"]
    if name == "first":
        expr = e.first()
    elif name == "last":
        expr = e.last()
    elif name == "sum":
        expr = e.sum()
    elif name == "max":
        expr = e.max()
    else:
        expr = e + 1

    op = pl.col("list").list.agg(expr) if p["method"] == "agg" else pl.col("list").list.eval(expr)
    sel = df.select_seq if p["seq"] else df.select
    return sel(op)["list"].to_list()
