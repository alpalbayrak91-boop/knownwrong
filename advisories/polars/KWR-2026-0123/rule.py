import random


def _fmt_label(val, on_dtype, sentinel):
    if val is None:
        return sentinel
    if on_dtype == "bool":
        return "true" if val else "false"
    return str(val)


def sample(rng: random.Random):
    on_dtype = rng.choice(["str", "i64", "bool"])
    multi_on = rng.choice([False, False, True])
    lazy = rng.choice([False, True])
    agg = rng.choice(["sum", "len", "min", "max", "first", "last", "mean", "median", None])

    n = rng.randint(2, 5)
    ids = [rng.choice(["a", "b"]) for _ in range(n)]
    non_null_vals = {"str": ["X", "Y"], "i64": [1, 2], "bool": [True, False]}[on_dtype]
    pool = non_null_vals + [None, None]
    cats = [rng.choice(pool) for _ in range(n)]
    vals = [rng.randint(1, 20) for _ in range(n)]

    if agg is None:
        seen = set()
        new_ids, new_cats, new_vals = [], [], []
        for i, c, v in zip(ids, cats, vals):
            if (i, c) not in seen:
                seen.add((i, c))
                new_ids.append(i)
                new_cats.append(c)
                new_vals.append(v)
        ids, cats, vals = new_ids, new_cats, new_vals

    idx = rng.randrange(len(ids))
    return {
        "id": ids,
        "cat": cats,
        "val": vals,
        "agg": agg,
        "index_key": ids[idx],
        "on_key": cats[idx],
        "on_dtype": on_dtype,
        "multi_on": multi_on,
        "lazy": lazy,
    }


def applies(p):
    if p["on_key"] is not None:
        return False
    return any(i == p["index_key"] and c is None for i, c in zip(p["id"], p["cat"]))


def workaround(p):
    import polars as pl

    sentinel = "__MISSING_SENTINEL__"
    on_dtype = p.get("on_dtype", "str")
    multi_on = p.get("multi_on", False)
    str_cats = [_fmt_label(c, on_dtype, sentinel) for c in p["cat"]]

    if multi_on:
        df = pl.DataFrame({"id": p["id"], "c1": str_cats, "c2": ["p"] * len(p["id"]), "val": p["val"]})
        if p.get("lazy", False):
            pairs = list(dict.fromkeys((c, "p") for c in str_cats))
            on_df = pl.DataFrame({"c1": [x[0] for x in pairs], "c2": [x[1] for x in pairs]})
            out = df.lazy().pivot(
                on=["c1", "c2"], on_columns=on_df, index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            ).collect()
        else:
            out = df.pivot(
                on=["c1", "c2"], index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            )
        sent_col = '{"%s","p"}' % sentinel
        if sent_col in out.columns:
            out = out.rename({sent_col: "null"})
        col = "null" if p["on_key"] is None else '{"%s","p"}' % _fmt_label(p["on_key"], on_dtype, sentinel)
    else:
        df = pl.DataFrame({"id": p["id"], "cat": str_cats, "val": p["val"]})
        if p.get("lazy", False):
            on_cols = list(dict.fromkeys(str_cats))
            out = df.lazy().pivot(
                on="cat", on_columns=on_cols, index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            ).collect()
        else:
            out = df.pivot(
                on="cat", index="id", values="val",
                aggregate_function=p["agg"], maintain_order=True,
            )
        if sentinel in out.columns:
            out = out.rename({sentinel: "null"})
        col = "null" if p["on_key"] is None else _fmt_label(p["on_key"], on_dtype, sentinel)

    ids = out["id"].to_list()
    value = out[col].to_list()[ids.index(p["index_key"])]
    if value is None:
        return None
    return float(value) if p["agg"] in ("mean", "median") else int(value)
