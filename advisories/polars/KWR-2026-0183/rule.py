import math
import random


def _clean(vals, cleaner):
    if cleaner == "drop_nulls":
        return [v for v in vals if v is not None]
    if cleaner == "drop_nans":
        return [v for v in vals if v is None or not (isinstance(v, float) and math.isnan(v))]
    if cleaner == "filter":
        return [v for v in vals if v is not None and ((isinstance(v, float) and math.isnan(v)) or v > 0)]
    return list(vals)


def sample(rng: random.Random):
    dtype = rng.choice(["Int64", "Float64", "String"])
    if dtype == "Float64":
        cleaner = rng.choice(["drop_nulls", "drop_nans", "none"])
    elif dtype == "Int64":
        cleaner = rng.choice(["drop_nulls", "drop_nulls", "filter", "none"])
    else:
        cleaner = rng.choice(["drop_nulls", "drop_nulls", "none"])
    op = rng.choice(["tail", "head", "slice", "last", "first"])
    k = rng.choice([0, 1, 2])
    mode = rng.choice(["group_by", "lazy_group_by", "dynamic", "rolling"])
    pos = rng.choice(["first", "middle", "last", "none", "multiple"])

    names = ["a", "b", "c", "d"]
    rng.shuffle(names)
    empty_val = (
        float("nan") if cleaner == "drop_nans"
        else -1 if cleaner == "filter"
        else None
    )
    seq = 1
    def next_val():
        nonlocal seq
        v = seq
        seq += 1
        if dtype == "Float64":
            return float(v)
        if dtype == "String":
            return f"s{v}"
        return v

    empty_keys = []
    if pos == "first":
        empty_keys = [names[0]]
    elif pos == "middle":
        empty_keys = [names[1]]
    elif pos == "last":
        empty_keys = [names[-1]]
    elif pos == "multiple":
        empty_keys = [names[0], names[2]]

    letters, nrs = [], []
    for name in names:
        rows = [empty_val] if name in empty_keys else [next_val() for _ in range(rng.randint(2, 4))]
        for v in rows:
            letters.append(name)
            nrs.append(v)
    return {"letters": letters, "nrs": nrs, "cleaner": cleaner, "op": op, "k": k, "dtype": dtype, "mode": mode}


def applies(p):
    if p["cleaner"] not in ("drop_nulls", "drop_nans"):
        return False
    if p["op"] not in ("head", "tail", "slice") or p["k"] <= 0:
        return False
    groups = {}
    for letter, value in zip(p["letters"], p["nrs"]):
        groups.setdefault(letter, []).append(value)
    saw_empty = False
    for letter in groups:
        cleaned = _clean(groups[letter], p["cleaner"])
        if not cleaned:
            saw_empty = True
        elif saw_empty:
            return True
    return False


def workaround(p):
    import polars as pl

    dtype_map = {"Int64": pl.Int64, "Float64": pl.Float64, "String": pl.String}
    df = pl.DataFrame({
        "letters": p["letters"],
        "nrs": pl.Series(p["nrs"], dtype=dtype_map[p["dtype"]]),
    })
    all_keys = df.select("letters").unique().sort("letters")
    if p["cleaner"] == "drop_nulls":
        cleaned = df.filter(pl.col("nrs").is_not_null())
    elif p["cleaner"] == "drop_nans":
        cleaned = df.filter(pl.col("nrs").is_null() | pl.col("nrs").is_not_nan())
    elif p["cleaner"] == "filter":
        cleaned = df.filter(pl.col("nrs") > 0)
    else:
        cleaned = df
    expr = pl.col("nrs")
    if p["op"] == "tail":
        expr = expr.tail(p["k"])
    elif p["op"] == "head":
        expr = expr.head(p["k"])
    elif p["op"] == "slice":
        expr = expr.slice(0, p["k"])
    elif p["op"] == "last":
        expr = expr.last()
    elif p["op"] == "first":
        expr = expr.first()
    grouped = cleaned.group_by("letters", maintain_order=True).agg(expr)
    out = all_keys.join(grouped, on="letters", how="left").sort("letters")
    if p["op"] in ("tail", "head", "slice"):
        out = out.with_columns(pl.col("nrs").fill_null(pl.lit([], dtype=pl.List(dtype_map[p["dtype"]]))))
    return [out["letters"].to_list(), out["nrs"].to_list()]
