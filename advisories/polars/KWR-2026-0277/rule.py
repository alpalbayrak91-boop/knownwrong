import random


def sample(rng: random.Random):
    n_rows = rng.choice([1, 2, 2, 3, 3, 4, 5, 6])
    inner_mode = rng.choice(["fixed", "varied", "single_elem", "neg", "dups"])
    rows = []
    for i in range(n_rows):
        if inner_mode == "single_elem":
            k = 1
        elif inner_mode == "fixed":
            k = rng.choice([2, 3])
        else:
            k = rng.randint(1, 4)
        if inner_mode == "neg":
            rows.append([rng.randint(-50, 50) for _ in range(k)])
        elif inner_mode == "dups":
            rows.append([rng.randint(1, 3) for _ in range(k)])
        else:
            rows.append([i * 10 + j + rng.randint(0, 2) for j in range(k)])
    offset = rng.randint(0, n_rows)
    length = rng.randint(0, n_rows)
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
    actual_len = max(0, min(p["slice_length"], len(p["rows"]) - p["slice_offset"]))
    if actual_len == 0:
        return False
    total = len(p["rows"]) + actual_len
    if not (p["seq"] or total <= 4):
        return False
    return (p["slice_offset"] > 0) or (
        p["position"] == "before" and actual_len < len(p["rows"])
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
