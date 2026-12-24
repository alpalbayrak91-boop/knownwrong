import random


def sample(rng: random.Random):
    nrows = rng.randint(3, 7)
    a = [rng.choice([1, 2, 3]) for _ in range(nrows)]
    dropna = rng.choice(["any", "all", None])
    sel = rng.choice([["b"], ["c"], ["b", "c"], ["a", "b"], ["c", "b", "a"], ["a", "b", "c"], "b", None])
    # Avoid rows that cause full-frame dropna to drop rows under dropna='any' (which raises ValueError on 2.0.x).
    allow_na = dropna in ("all", None) or isinstance(sel, str)
    b = [None if (allow_na and rng.random() < 0.25) else float(rng.randint(1, 20)) for _ in range(nrows)]
    c = [None if (allow_na and rng.random() < 0.25) else float(rng.randint(1, 20)) for _ in range(nrows)]
    n = rng.choice([0, 1, -1])
    sort = rng.choice([True, False])
    return {"a": a, "b": b, "c": c, "sel": sel, "n": n, "dropna": dropna, "sort": sort}


def applies(p):
    if p["dropna"] not in ("any", "all"):
        return False
    sel = p["sel"]
    if not isinstance(sel, list):
        return False
    return sel != ["a", "b", "c"]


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
