import random


def sample(rng: random.Random):
    size = rng.choice([1, 2, 3, 4, 5, 6, 8])
    key_kind = rng.choice(["str", "int"])
    if key_kind == "str":
        keys = [chr(65 + i) for i in range(size)]
    else:
        keys = list(range(1, size + 1))

    expr = rng.choice(["lit_series", "lit_series", "int_range", "arange", "row_index", "lit_explode", "lit_scalar"])
    if expr == "lit_scalar":
        values = [rng.choice([1, 7, 42])] * size
    elif expr in ("int_range", "arange", "row_index"):
        values = list(range(size))
    elif expr == "lit_explode":
        if rng.random() < 0.2:
            values = [rng.choice([5, 9])] * size
        else:
            values = list(range(size))
    else:
        if rng.random() < 0.15:
            values = [rng.choice([10, 20])] * size
        else:
            v_kind = rng.choice(["int", "str", "float"])
            if v_kind == "int":
                values = [rng.randint(1, 100) for _ in range(size)]
            elif v_kind == "str":
                values = [f"v{i}" for i in rng.sample(range(1, 50), size)]
            else:
                values = [float(i) for i in rng.sample(range(1, 50), size)]
            if size >= 2 and len(set(values)) == 1:
                values[0] = values[0] + (1 if isinstance(values[0], (int, float)) else "x")

    mode = rng.choice(["default", "default", "sort", "keep_none", "subset_a", "ordered", "keep_last", "keep_first", "none", "materialized"])
    return {"keys": keys, "values": values, "expr": expr, "mode": mode}


def applies(p):
    if len(p["keys"]) < 2:
        return False
    if p["mode"] not in ("default", "sort", "keep_none", "subset_a"):
        return False
    expr = p.get("expr", "lit_series")
    if expr == "lit_scalar":
        return False
    if expr in ("lit_series", "lit_explode") and len(set(p["values"])) <= 1:
        return False
    return True


def workaround(p):
    import polars as pl

    kind = p.get("expr", "lit_series")
    if kind == "lit_series":
        e = pl.lit(pl.Series("v", p["values"]))
    elif kind == "lit_scalar":
        e = pl.lit(p["values"][0] if p["values"] else 0)
    elif kind == "int_range":
        e = pl.int_range(pl.len())
    elif kind == "arange":
        e = pl.arange(0, pl.len())
    elif kind == "row_index":
        e = pl.row_index().cast(pl.Int64)
    else:
        e = pl.lit(p["values"], dtype=pl.List(pl.Int64)).explode()

    df = pl.DataFrame({"a": p["keys"]}).lazy().unique(maintain_order=True).with_columns(e.alias("v")).collect()
    mode = p["mode"]
    if mode in ("default", "materialized"):
        df = df.unique()
    elif mode == "ordered":
        df = df.unique(maintain_order=True)
    elif mode == "keep_last":
        df = df.unique(keep="last")
    elif mode == "keep_first":
        df = df.unique(keep="first")
    elif mode == "keep_none":
        df = df.unique(keep="none")
    elif mode == "subset_a":
        df = df.unique(subset=["a"])
    df = df.sort("a")
    return [df["a"].to_list(), df["v"].to_list()]
