import random


def _matches(row, col, val, op):
    idx = {"key": 0, "ts": 1, "active": 2}
    if op == "binary":
        return row[2] is True and row[1] < 3
    v = row[idx[col]]
    if op == "eq":
        return v == val
    if op == "lt":
        return v < val
    if op == "gt":
        return v > val
    raise ValueError(op)


def sample(rng: random.Random):
    n_keys = rng.choice([1, 2])
    rows = []
    ts = 1
    for k in ["a", "b"][:n_keys]:
        for _ in range(rng.randint(2, 4)):
            rows.append((k, ts, rng.choice([True, False])))
            ts += 1
    keep = rng.choice(["first", "last"])
    op = rng.choice(["eq", "eq", "lt", "gt", "binary"])
    if op == "eq":
        col = rng.choice(["active", "active", "key"])
        val = rng.choice([True, False]) if col == "active" else rng.choice(["a", "b"])
    elif op in ("lt", "gt"):
        col = "ts"
        val = rng.randint(1, ts - 1)
    else:
        col = "active"
        val = True
    return {
        "rows": rows,
        "keep": keep,
        "column": col,
        "value": val,
        "op": op,
        "subset": ["key"],
        "maintain_order": rng.choice([True, False]),
        "streaming": rng.random() < 0.25,
    }


def applies(p):
    keep = p["keep"]
    op = p.get("op", "eq")
    col = p["column"]
    val = p["value"]
    subset = p.get("subset", ["key"])
    if keep not in ("first", "last") or op == "binary" or col in subset:
        return False
    groups = {}
    for r in sorted(p["rows"], key=lambda x: x[1]):
        groups.setdefault(r[0], []).append(r)
    for g in groups.values():
        selected = g[0] if keep == "first" else g[-1]
        if not _matches(selected, col, val, op):
            if any(_matches(r, col, val, op) for r in g):
                return True
    return False


def workaround(p):
    import polars as pl

    frame = pl.DataFrame({
        "key": [r[0] for r in p["rows"]],
        "ts": [r[1] for r in p["rows"]],
        "active": [r[2] for r in p["rows"]],
    })
    subset = p.get("subset", ["key"])
    col, val, op = p["column"], p["value"], p.get("op", "eq")
    if op == "binary":
        expr = (pl.col("active") == True) & (pl.col("ts") < 3)  # noqa: E712
    elif op == "eq":
        expr = pl.col(col) == val
    elif op == "lt":
        expr = pl.col(col) < val
    else:
        expr = pl.col(col) > val
    result = (
        frame.lazy()
        .sort("ts")
        .unique(subset=subset, keep=p["keep"], maintain_order=p.get("maintain_order", True))
        .filter(expr)
        .collect(predicate_pushdown=False)
        .sort("key")
    )
    return [[k, t] for k, t in zip(result["key"].to_list(), result["ts"].to_list())]
