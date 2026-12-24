import random


def sample(rng: random.Random):
    nrows = rng.randint(1, 8)
    a = [rng.choice([-5, 0, 1, 2, 3, 7]) for _ in range(nrows)]
    dropna = rng.choice(["any", "all", None])
    sel = rng.choice([["b"], ["c"], ["b", "c"], ["a", "b"], ["c", "b", "a"], ["a", "b", "c"], "b", None])
    # Under dropna='any' with a list selection, pandas 2.0.x raises ValueError if full-frame dropna drops any row.
    allow_na = dropna in ("all", None) or not isinstance(sel, list)
    na_prob = rng.choice([0.0, 0.3, 0.7]) if allow_na else 0.0
    b = [None if rng.random() < na_prob else float(rng.randint(-10, 20)) for _ in range(nrows)]
    c = [None if rng.random() < na_prob else float(rng.randint(-10, 20)) for _ in range(nrows)]
    n = rng.choice([-3, -1, 0, 1, 2, 5])
    sort = rng.choice([True, False])
    return {"a": a, "b": b, "c": c, "sel": sel, "n": n, "dropna": dropna, "sort": sort}


def _full_frame_drops_rows(p):
    dropna = p["dropna"]
    rows = zip(p["a"], p["b"], p["c"])
    if dropna == "any":
        return any(any(v is None for v in row) for row in rows)
    if dropna == "all":
        return any(all(v is None for v in row) for row in rows)
    return False


def applies(p):
    if p["dropna"] not in ("any", "all"):
        return False
    sel = p["sel"]
    if not isinstance(sel, list) or sel == ["a", "b", "c"]:
        return False
    return not _full_frame_drops_rows(p)


def workaround(p):
    import pandas as pd
    df = pd.DataFrame({"a": p["a"], "b": p["b"], "c": p["c"]})
    sel = p["sel"]
    dropna = p["dropna"]
    sort = p.get("sort", True)
    if dropna in ("any", "all"):
        cols = [sel] if isinstance(sel, str) else (sel if sel is not None else list(df.columns))
        mask = df[cols].notna().all(axis=1) if dropna == "any" else df[cols].notna().any(axis=1)
        df = df.loc[mask]
    gb = df.groupby("a", sort=sort)
    if sel is not None:
        gb = gb[sel]
    res = gb.nth(p["n"], dropna=None)
    if isinstance(res, pd.Series):
        return {"kind": "series", "name": str(res.name), "index": [int(i) for i in res.index],
                "values": [None if pd.isna(v) else float(v) for v in res.tolist()]}
    return {"kind": "frame", "columns": [str(col) for col in res.columns],
            "index": [int(i) for i in res.index],
            "values": [[None if pd.isna(v) else float(v) for v in row] for row in res.to_numpy().tolist()]}
