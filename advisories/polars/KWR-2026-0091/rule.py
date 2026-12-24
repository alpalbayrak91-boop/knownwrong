import random


def sample(rng: random.Random):
    other_cols = rng.choice([1, 2, 3, 5])
    base_empty = rng.random() < 0.55
    if base_empty:
        base_cols, base_rows = 0, 0
    else:
        base_cols = other_cols
        base_rows = rng.choice([0, 1, 2, 4, 12])
    other_rows = rng.choice([0, 1, 2, 3, 5, 12])
    return {
        "op": rng.choice(["vstack", "concat_vertical", "concat_diagonal"]),
        "in_place": rng.choice([False, True]),
        "base_cols": base_cols,
        "base_rows": base_rows,
        "other_rows": other_rows,
        "other_cols": other_cols,
    }


def applies(p):
    return p["base_cols"] == 0 and p["other_rows"] > 0 and p["op"] != "concat_diagonal"


def workaround(p):
    import polars as pl

    col_names = [f"c{i}" for i in range(p["other_cols"])]
    if p["base_cols"] == 0:
        base = pl.DataFrame()
    else:
        base = pl.DataFrame(
            {c: pl.Series(list(range(p["base_rows"])), dtype=pl.Int64) for c in col_names}
        )
    other = pl.DataFrame(
        {c: pl.Series(list(range(p["other_rows"])), dtype=pl.Int64) for c in col_names}
    )
    out = pl.concat([base, other], how="diagonal")
    return [out.height, out.width]
