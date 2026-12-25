import random


def sample(rng: random.Random):
    nrows = rng.randint(2, 5)
    ncols = rng.randint(2, 6)
    rows = [[0] * ncols for _ in range(nrows)]
    max_col = rng.randint(0, ncols - 1)
    n_nz = rng.randint(1, min(6, nrows * (max_col + 1)))
    for _ in range(n_nz):
        r = rng.randrange(nrows)
        c = rng.randint(0, max_col)
        rows[r][c] = rng.choice([-3, -1, 1, 2, 5])
    k = rng.randint(-(nrows - 1), ncols - 1)
    dtype = rng.choice(["float64", "float32", "int64", "int32"])
    return {"rows": rows, "k": k, "dtype": dtype}


def applies(p):
    rows = p["rows"]
    k = p["k"]
    nrows = len(rows)
    ncols = len(rows[0])
    if not (-nrows < k < ncols):
        return False
    # DIA from dense stores only diagonals that contain at least one nonzero,
    # and its data width L is (max nonzero column index + 1).
    offsets = set()
    max_col = -1
    for i in range(nrows):
        for j in range(ncols):
            if rows[i][j] != 0:
                offsets.add(j - i)
                if j > max_col:
                    max_col = j
    if k not in offsets:
        return False
    data_cols = max_col + 1
    return data_cols < min(nrows + k, ncols)


def workaround(p):
    import numpy as np
    from scipy.sparse import dia_matrix
    arr = np.asarray(p["rows"], dtype=p.get("dtype", "float64"))
    return [float(v) for v in dia_matrix(arr).tocsr().diagonal(p["k"]).tolist()]
