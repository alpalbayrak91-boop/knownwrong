import random


def sample(rng: random.Random):
    nrows = rng.randint(1, 5)
    ncols = rng.randint(1, 4)
    fmt = rng.choice(["coo", "csr", "csc", "lil", "dok"])
    target = "array" if (ncols == 1 and fmt in ("coo", "csr", "csc") and rng.random() < 0.5) else "df"
    use_int = rng.random() < 0.3
    coords = [(r, c) for r in range(nrows) for c in range(ncols)]
    k = rng.randint(0, min(len(coords), 8))
    chosen = rng.sample(coords, k)
    rng.shuffle(chosen)
    rows, cols, vals = [], [], []
    for r, c in chosen:
        rows.append(r)
        cols.append(c)
        if rng.random() < 0.35:
            vals.append(0 if use_int else 0.0)
        else:
            v = rng.choice([-5, -2, -1, 1, 2, 3, 7])
            vals.append(int(v) if use_int else float(v) + rng.choice([0.0, 0.5]))
    return {"shape": [nrows, ncols], "rows": rows, "cols": cols, "vals": vals, "format": fmt, "target": target}


def applies(p):
    if p.get("target", "df") == "array" and p["format"] == "coo":
        seen_zero = False
        for v in p["vals"]:
            if float(v) == 0.0:
                seen_zero = True
            elif seen_zero:
                return True
        return False
    by_col = {}
    for r, c, v in zip(p["rows"], p["cols"], p["vals"]):
        by_col.setdefault(c, {})
        by_col[c][r] = by_col[c].get(r, 0.0) + float(v)
    for entries in by_col.values():
        seen_zero = False
        for r in sorted(entries):
            if entries[r] == 0.0:
                seen_zero = True
            elif seen_zero:
                return True
    return False


def workaround(p):
    import pandas as pd
    from scipy.sparse import coo_matrix

    matrix = coo_matrix(
        (p["vals"], (p["rows"], p["cols"])), shape=tuple(p["shape"])
    )
    if p["format"] == "csr":
        matrix = matrix.tocsr()
    elif p["format"] == "csc":
        matrix = matrix.tocsc()
    elif p["format"] == "lil":
        matrix = matrix.tolil()
    elif p["format"] == "dok":
        matrix = matrix.todok()
    elif p["format"] == "bsr":
        matrix = matrix.tobsr()
    clean = matrix.tocsc().copy()
    clean.eliminate_zeros()
    if p.get("target", "df") == "array" and p["shape"][1] == 1:
        arr = pd.arrays.SparseArray.from_spmatrix(clean)
        return [[float(v)] for v in arr.to_dense().tolist()]
    frame = pd.DataFrame.sparse.from_spmatrix(clean)
    return [[float(value) for value in row] for row in frame.sparse.to_dense().to_numpy().tolist()]
