"""Condition and workaround rule for KWR-2026-0315."""


def sample(rng):
    ncols = rng.randint(1, 3)
    nrows = rng.choice([0, 1, 2, 3, 4])
    cols = [chr(ord("A") + i) for i in range(ncols)]
    lines = [",".join(cols)]
    for _ in range(nrows):
        lines.append(",".join(str(rng.randint(0, 50)) for _ in range(ncols)))
    csv_text = "\n".join(lines) + "\n"

    row_index = rng.choice([None, None, "index", "idx", "rid"])
    via = rng.choice(["method", "scan"])
    offset = rng.choice([0, 0, 1, 5, 10]) if row_index is not None else 0
    include_file_paths = rng.choice([None, None, "fpath"])

    # Keep at least one CSV column in original order when selecting:
    # reordering alongside include_file_paths panics in 1.10.0, and selecting
    # zero CSV columns remains unfixed in 1.11.0.
    select = None
    if rng.random() < 0.45:
        chosen = set(rng.sample(cols, k=rng.randint(1, ncols)))
        kept_csv = [c for c in cols if c in chosen]
        extra = []
        if row_index is not None and rng.random() < 0.6:
            extra.append(row_index)
        if include_file_paths is not None and rng.random() < 0.6:
            extra.append(include_file_paths)
        select = (
            ([row_index] if row_index in extra else [])
            + kept_csv
            + ([include_file_paths] if include_file_paths in extra else [])
        )

    streaming = rng.choice([True, True, False])
    no_opt = rng.choice([False, False, False, True])
    return {
        "csv": csv_text,
        "row_index": row_index,
        "via": via,
        "offset": offset,
        "include_file_paths": include_file_paths,
        "select": select,
        "streaming": streaming,
        "no_opt": no_opt,
    }


def applies(p):
    has_rows = len(p["csv"].splitlines()) > 1
    sel = p.get("select")
    fpath = p.get("include_file_paths")
    no_opt = bool(p.get("no_opt"))
    if p["streaming"]:
        if not has_rows:
            return False
        if no_opt:
            return p.get("row_index") is not None
        has_kept_index = p.get("row_index") is not None and (sel is None or p["row_index"] in sel)
        has_selected_path = fpath is not None and sel is not None and fpath in sel
        return has_kept_index or has_selected_path
    if no_opt:
        return False
    return fpath is not None and sel is not None and fpath not in sel


def workaround(p):
    import os
    import tempfile
    import polars as pl

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write(p["csv"])

        df = pl.read_csv(path)
        if p.get("row_index") is not None:
            df = df.with_row_index(p["row_index"], offset=p.get("offset", 0))
        if p.get("include_file_paths") is not None:
            df = df.with_columns(pl.lit(path).alias(p["include_file_paths"]))
        if p.get("select") is not None:
            df = df.select(p["select"])

        rows = [["<PATH>" if v == path else v for v in row] for row in df.rows()]
        return {"columns": list(df.columns), "rows": rows}
