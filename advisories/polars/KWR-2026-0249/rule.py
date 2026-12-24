import random


def _sort_polars(rows, descending=False):
    nulls = [r for r in rows if r[0] is None]
    non_nulls = sorted((r for r in rows if r[0] is not None), key=lambda r: r[0], reverse=descending)
    return nulls + non_nulls


def sample(rng: random.Random):
    size = rng.choice([0, 1, 2, 3, 4, 6])
    if rng.random() < 0.25 and size >= 2:
        keys = [rng.choice([None, 1, 2, 3, 4]) for _ in range(size)]
        if all(k is None for k in keys):
            keys[0] = 1
    else:
        keys = rng.sample(range(1, 20), size)
        rng.shuffle(keys)
    n_groups = max(1, rng.randint(1, max(1, size)))
    labels = ["A", "B", "C", "D"][:n_groups]
    ids = [rng.choice(labels) for _ in range(size)]
    keep = rng.choice(["last", "first", "none"])
    col = rng.choice(["id", "id", "id", "order"])
    tail = rng.choice(["sort", "sort", "unique_unordered", "group_sum", "none"])
    return {
        "order": keys,
        "id": ids,
        "key": "order",
        "col": col,
        "keep": keep,
        "desc1": rng.choice([False, True]),
        "desc2": rng.choice([False, True]),
        "mo": rng.choice([False, True]),
        "tail": tail,
    }


def _pick_by_group(rows, col, keep):
    picked = {}
    for r in rows:
        g = r[0] if col == "order" else r[1]
        if keep == "first":
            if g not in picked:
                picked[g] = r[0]
        else:
            picked[g] = r[0]
    return picked


def applies(p):
    keep = p.get("keep", "last")
    if keep not in ("first", "last"):
        return False
    if p["col"] == p["key"]:
        return False
    if p.get("tail", "sort") == "none":
        return False
    raw = list(zip(p["order"], p["id"]))
    if len(raw) < 2:
        return False
    s_rows = _sort_polars(raw, descending=p.get("desc1", False))
    p_raw = _pick_by_group(raw, p["col"], keep)
    p_sorted = _pick_by_group(s_rows, p["col"], keep)
    if p.get("tail") == "group_sum":
        s_raw = {k: (v or 0) for k, v in p_raw.items()}
        s_srt = {k: (v or 0) for k, v in p_sorted.items()}
        return s_raw != s_srt
    return p_raw != p_sorted


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"order": p["order"], "id": p["id"]})
    tail = p.get("tail", "sort")
    q = (df.lazy()
           .sort(p["key"], descending=p.get("desc1", False))
           .unique([p["col"]], keep=p.get("keep", "last"), maintain_order=p.get("mo", False))
           .collect()
           .lazy())
    if tail == "sort":
        q = q.sort([p["key"], "id"], descending=[p.get("desc2", False), False])
    elif tail == "unique_unordered":
        q = q.unique([p["col"]], maintain_order=False)
    elif tail == "group_sum":
        return q.group_by("id").agg(pl.col("order").sum()).sort("id").collect().to_dict(as_series=False)
    out = q.collect()
    if tail in ("unique_unordered", "none"):
        out = out.sort([p["key"], "id"])
    return [out["order"].to_list(), out["id"].to_list()]
