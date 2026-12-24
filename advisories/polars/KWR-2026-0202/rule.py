import random


def sample(rng: random.Random):
    rgs = rng.choice([5, 10, 20])
    n_rows = rng.choice([rgs, rgs + rgs // 2, 2 * rgs, 2 * rgs + 1, 2 * rgs + rgs // 2, 3 * rgs, 4 * rgs])
    n_cols = rng.choice([1, 2])
    parallel = rng.choice(["auto", "auto", "row_groups", "columns", "none"])
    offset = rng.choice([0, 3, max(0, rgs - 2), rgs, rgs + 2, min(n_rows - 1, 2 * rgs)])
    if offset > n_rows:
        offset = max(0, n_rows - 2)
    length = rng.choice([0, 2, 4, 6, rgs])
    index_before = rng.random() < 0.8
    via_scan = rng.random() < 0.25 if index_before else False
    streaming = False
    return {
        "n_rows": n_rows,
        "row_group_size": rgs,
        "offset": offset,
        "length": length,
        "index_before_slice": index_before,
        "n_cols": n_cols,
        "parallel": parallel,
        "via_scan": via_scan,
        "streaming": streaming,
    }


def applies(p):
    if not p["index_before_slice"]:
        return False
    if p["length"] <= 0 or p["offset"] <= 0 or p["offset"] >= p["n_rows"]:
        return False
    rgs = p["row_group_size"]
    # Polars write_parquet(row_group_size=rgs) splits n_rows into max(1, n_rows // rgs)
    # roughly equal row groups (not ceil(n_rows / rgs) with a short trailing group).
    n_rg = max(1, p["n_rows"] // rgs)
    if n_rg < 2:
        return False
    rg0_rows = p["n_rows"] // n_rg
    # Slice must reach a row group after the first (RG0 is rows 0..rg0_rows-1).
    end = min(p["n_rows"], p["offset"] + p["length"])
    if end <= rg0_rows:
        return False
    parallel = p.get("parallel", "auto")
    n_cols = p.get("n_cols", 1)
    if parallel == "row_groups":
        return True
    if parallel == "auto":
        return n_rg > n_cols
    return False


def workaround(p):
    import os
    import tempfile

    import polars as pl

    n_cols = p.get("n_cols", 1)
    parallel = p.get("parallel", "auto")
    via_scan = p.get("via_scan", False)
    streaming = p.get("streaming", False)

    data = {"ref": list(range(p["n_rows"]))}
    if n_cols >= 2:
        data["extra"] = [i % 3 for i in range(p["n_rows"])]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.parquet")
        pl.DataFrame(data).write_parquet(path, row_group_size=p["row_group_size"])
        if via_scan and p["index_before_slice"]:
            lf = pl.scan_parquet(path, parallel=parallel, row_index_name="index")
            lf = lf.slice(p["offset"], p["length"])
        else:
            lf = pl.scan_parquet(path, parallel=parallel)
            if p["index_before_slice"]:
                lf = lf.with_row_index().slice(p["offset"], p["length"])
            else:
                lf = lf.slice(p["offset"], p["length"]).with_row_index()
        df = lf.collect(slice_pushdown=False, streaming=streaming)
        return {"index": df["index"].to_list(), "ref": df["ref"].to_list()}
