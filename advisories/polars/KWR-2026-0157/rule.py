import random


def sample(rng: random.Random):
    container = rng.choice(["list", "list", "array"])
    dtype = rng.choice(["bool", "bool", "bool", "int"])
    maintain_order = rng.random() < 0.25
    val_pool = [True, False, None] if dtype == "bool" else [0, 1, None]

    if container == "array":
        width = rng.choice([1, 2, 3, 4, 8, 9])
        n_rows = rng.randint(1, 5)
        rows = [[rng.choice(val_pool) for _ in range(width)] for _ in range(n_rows)]
    else:
        n_rows = rng.randint(1, 5)
        rows = []
        for _ in range(n_rows):
            if rng.random() < 0.2:
                rows.append([None] * rng.choice([7, 8, 63, 64, 65]))
            else:
                k = rng.randint(0, 5)
                rows.append([rng.choice(val_pool) for _ in range(k)])
    return {"container": container, "dtype": dtype, "maintain_order": maintain_order, "rows": rows}


def applies(p):
    if p["dtype"] != "bool" or p["maintain_order"]:
        return False
    flat = []
    spans = []
    for row in p["rows"]:
        start = len(flat)
        flat.extend(row)
        spans.append((start, len(row)))
    for start, length in spans:
        if length == 0 or (length % 64 == 0 and start % 8 == 0):
            continue
        row = flat[start:start + length]
        null_count = sum(1 for v in row if v is None)
        if null_count == 0:
            continue
        row_end = start + length
        if length % 64 == 0:
            tail_end = ((row_end + 7) // 8) * 8
        else:
            tail_end = max(((row_end + 7) // 8) * 8, start + ((length + 63) // 64) * 64)
        tail_end = min(len(flat), tail_end)
        extra_trues = sum(1 for v in flat[row_end:tail_end] if v is True)
        if extra_trues == 0:
            continue
        own_trues = sum(1 for v in row if v is True)
        non_null = length - null_count
        if (own_trues != 0) != (own_trues + extra_trues != 0) or (own_trues != non_null) != (own_trues + extra_trues != non_null):
            return True
    return False


def workaround(p):
    import polars as pl

    inner = pl.Boolean if p["dtype"] == "bool" else pl.Int64
    if p["container"] == "array":
        width = len(p["rows"][0])
        df = pl.DataFrame({"list_col": p["rows"]}, schema={"list_col": pl.Array(inner, width)})
        out = df.with_columns(pl.col("list_col").arr.unique(maintain_order=True).alias("set_col"))
    else:
        df = pl.DataFrame({"list_col": p["rows"]}, schema={"list_col": pl.List(inner)})
        out = df.with_columns(pl.col("list_col").list.unique(maintain_order=True).alias("set_col"))
    return out["set_col"].to_list()
