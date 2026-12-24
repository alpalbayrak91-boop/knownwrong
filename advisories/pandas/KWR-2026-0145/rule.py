import random


def sample(rng: random.Random):
    nr = rng.choice([2, 3, 4])
    nc = rng.choice([2, 3, 4])
    r_pool = rng.choice([
        ["a", "b", "c", "d"][:nr],
        ["e", "2", "z", "10"][:nr],
        ["West", "East", "North", "South"][:nr],
    ])
    c_pool = rng.choice([
        ["w", "x", "y", "z"][:nc],
        ["Urban", "Rural", "Suburban", "Other"][:nc],
    ])
    all_pairs = [(r, c) for r in r_pool for c in c_pool]
    sort = rng.choice([True, False])
    level = rng.choice([0, 1, -1])
    container = rng.choice(["Series", "DataFrame"])

    v = level if level >= 0 else 2 + level
    mode = rng.random()
    if mode < 0.25:
        k = rng.randint(2, len(all_pairs))
        pairs = rng.sample(all_pairs, k)
        pairs.sort(key=(lambda t: (t[0], t[1])) if v == 1 else (lambda t: (t[1], t[0])))
    elif mode < 0.40:
        r_ord = list(r_pool)
        c_ord = list(c_pool)
        rng.shuffle(r_ord)
        rng.shuffle(c_ord)
        if v == 1:
            pairs = [(r, c) for r in r_ord for c in c_ord]
        else:
            pairs = [(c, r) for r in r_ord for c in c_ord]
    elif mode < 0.50:
        if rng.random() < 0.5:
            r0 = rng.choice(r_pool)
            pairs = [(r0, c) for c in rng.sample(c_pool, rng.randint(2, nc))]
        else:
            c0 = rng.choice(c_pool)
            pairs = [(r, c0) for r in rng.sample(r_pool, rng.randint(2, nr))]
    else:
        k = rng.randint(3, min(len(all_pairs), 8))
        pairs = rng.sample(all_pairs, k)

    rows = [t[0] for t in pairs]
    cols = [t[1] for t in pairs]
    vals = [float(i + 1) for i in range(len(pairs))]
    return {
        "rows": rows,
        "cols": cols,
        "vals": vals,
        "level": level,
        "sort": sort,
        "container": container,
    }


def applies(p):
    if p["sort"]:
        return False
    lvl = p.get("level", -1)
    v = lvl if lvl >= 0 else 2 + lvl
    row_keys, col_keys = (p["rows"], p["cols"]) if v == 1 else (p["cols"], p["rows"])
    rows_fa = list(dict.fromkeys(row_keys))
    cols_fa = list(dict.fromkeys(col_keys))
    if len(rows_fa) < 2 or len(cols_fa) < 2:
        return False
    pairs = list(zip(row_keys, col_keys))
    full_fa = [(r, c) for r in rows_fa for c in cols_fa]
    if pairs == full_fa:
        return False
    if rows_fa != sorted(rows_fa) or cols_fa != sorted(cols_fa):
        return True
    return pairs != sorted(pairs)


def workaround(p):
    import pandas as pd

    lvl = p.get("level", -1)
    v = lvl if lvl >= 0 else 2 + lvl
    row_keys, col_keys = (p["rows"], p["cols"]) if v == 1 else (p["cols"], p["rows"])
    mi = pd.MultiIndex.from_arrays([p["rows"], p["cols"]])
    if p.get("container", "Series") == "DataFrame":
        obj = pd.DataFrame({"val": p["vals"]}, index=mi)
        df = obj.unstack(level=lvl, sort=True)
        if not p["sort"]:
            r_order = list(dict.fromkeys(row_keys))
            c_order = list(dict.fromkeys(col_keys))
            df = df.reindex(index=r_order, columns=pd.MultiIndex.from_product([["val"], c_order]))
        cols = [str(c[1]) for c in df.columns]
    else:
        obj = pd.Series(p["vals"], index=mi)
        df = obj.unstack(level=lvl, sort=True)
        if not p["sort"]:
            r_order = list(dict.fromkeys(row_keys))
            c_order = list(dict.fromkeys(col_keys))
            df = df.reindex(index=r_order, columns=c_order)
        cols = [str(c) for c in df.columns]
    return {
        "index": [str(i) for i in df.index],
        "columns": cols,
        "values": [
            [None if pd.isna(x) else float(x) for x in row]
            for row in df.to_numpy()
        ],
    }
