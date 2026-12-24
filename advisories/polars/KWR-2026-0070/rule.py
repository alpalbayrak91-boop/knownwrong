import random


def sample(rng: random.Random):
    mode = rng.choice([
        "replace_strict_over", "replace_over", "replace_strict_groupby",
        "replace_strict_plain", "implode_groupby",
    ])
    if mode == "implode_groupby":
        keys = [rng.randint(0, 9) for _ in range(rng.randint(1, 4))]
        vals = [rng.randint(10, 19) for _ in range(rng.randint(1, 4))]
        return {"mode": mode, "lookup_kind": "series", "cat": ["a"], "keys": keys, "vals": vals, "default": None}

    kind = rng.choice(["series", "series", "list", "dict"])
    key_dtype = rng.choice(["str", "int"])
    n_keys = rng.choice([1, 2, 3, 4])
    if key_dtype == "str":
        keys = list("abcde")[:n_keys]
    else:
        keys = [10 + i for i in range(n_keys)]

    if mode == "replace_over":
        vals = (["x", "y", "z", "w"][:n_keys] if key_dtype == "str" else [100 + i for i in range(n_keys)])
        default = None
    else:
        vals = [100 + i for i in range(n_keys)]
        default = -1

    n_rows = rng.choice([1, 2, 3, 4, 5])
    cat = [rng.choice(keys) for _ in range(n_rows)]
    return {"mode": mode, "lookup_kind": kind, "cat": cat, "keys": keys, "vals": vals, "default": default}


def applies(p):
    mode = p["mode"]
    if mode == "implode_groupby":
        return True
    if mode == "replace_strict_plain":
        return False
    if p["lookup_kind"] == "dict":
        return False
    if p["lookup_kind"] == "list" and mode != "replace_over":
        return False
    return any(c in p["keys"][1:] for c in p["cat"])


def workaround(p):
    import polars as pl

    mode = p["mode"]
    if mode == "implode_groupby":
        df = pl.DataFrame({"g": [1] * len(p["keys"]), "a": p["keys"]})
        out = df.group_by("g").agg(x=pl.col("a").implode().list.concat(pl.lit(p["vals"])))
        return out["x"].to_list()

    df = pl.DataFrame({"cat": p["cat"]})
    mapping = dict(zip(p["keys"], p["vals"]))
    if mode == "replace_over":
        return df.select(pl.col("cat").replace(mapping).over("cat").alias("out"))["out"].to_list()
    if mode == "replace_strict_groupby":
        expr = pl.col("cat").replace_strict(mapping, default=p["default"])
        return df.group_by("cat", maintain_order=True).agg(expr.alias("out")).sort("cat")["out"].to_list()
    expr = pl.col("cat").replace_strict(mapping, default=p["default"])
    if mode == "replace_strict_over":
        expr = expr.over("cat")
    return df.select(expr.alias("out"))["out"].to_list()
