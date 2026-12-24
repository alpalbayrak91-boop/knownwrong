import random


def sample(rng: random.Random):
    how = rng.choice(["left", "left", "outer", "inner", "asof"])
    pred = rng.choice(["fill_true", "fill_false", "not_fill_false", "int_ne_2", "int_eq_1"])
    is_int = pred.startswith("int_")

    ids = sorted(rng.sample(range(5), k=rng.randint(1, 4)))
    keys = sorted(rng.sample(range(5), k=rng.randint(1, 4)))
    if is_int:
        flags = [rng.choice([1, 2, 3]) for _ in keys]
    else:
        flags = [rng.choice([True, False]) for _ in keys]

    return {"ids": ids, "keys": keys, "flags": flags, "how": how, "pred": pred}


def applies(p):
    how = p["how"]
    pred = p["pred"]
    if how not in ("left", "outer", "asof"):
        return False
    if pred == "int_eq_1":
        return False

    ids = p["ids"]
    keys = p["keys"]
    flags = p["flags"]
    right_map = dict(zip(keys, flags))

    def matched_flag(i):
        if how == "asof":
            m = None
            for k, v in sorted(zip(keys, flags)):
                if k <= i:
                    m = v
            return m
        return right_map.get(i)

    # For outer and asof joins, pushing fill_null(False) down to right removes the
    # post-join filter completely, so rows that should be False (unmatched or False) survive.
    if pred == "fill_false":
        if how == "left":
            return False
        return any(matched_flag(i) in (None, False) for i in ids)

    if pred == "fill_true":
        drop_val = False
    elif pred == "not_fill_false":
        drop_val = True
    elif pred == "int_ne_2":
        drop_val = 2
    else:
        return False

    return any(matched_flag(i) == drop_val for i in ids)


def workaround(p):
    import polars as pl

    how = p["how"]
    pred_kind = p["pred"]
    ids = pl.LazyFrame({"id": p["ids"]})
    filters = pl.LazyFrame({"id": p["keys"], "flag": p["flags"]})

    if how == "asof":
        joined = ids.set_sorted("id").join_asof(filters.set_sorted("id"), on="id")
    else:
        joined = ids.join(filters, how=how, on="id")

    c = pl.col("flag")
    pred = {
        "fill_true": c.fill_null(True),
        "fill_false": c.fill_null(False),
        "not_fill_false": ~c.fill_null(False),
        "int_ne_2": c.fill_null(1) != 2,
        "int_eq_1": c.fill_null(1) == 1,
    }[pred_kind]
    out = joined.filter(pred).collect(predicate_pushdown=False).sort("id")
    return {"id": out["id"].to_list(), "flag": out["flag"].to_list()}
