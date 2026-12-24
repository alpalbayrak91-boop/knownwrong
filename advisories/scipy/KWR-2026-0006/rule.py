import random


def sample(rng: random.Random):
    n = rng.randint(3, 7)
    m = rng.choice([n, n, max(3, n - 1), min(8, n + 1)])
    rows = [[0] * m for _ in range(n)]
    dtype = rng.choice(["int8", "uint8", "int32", "int64", "float32", "float64", "complex64", "complex128", "bool"])
    order = rng.choice(["C", "F", "NC"])
    val = True if dtype == "bool" else (rng.randint(1, 5) if dtype.startswith("uint") else rng.choice([1, -1, 2]))
    for i in range(min(n, m)):
        if rng.random() < 0.7:
            rows[i][i] = val
    for _ in range(rng.randint(1, 5)):
        r = rng.randrange(n)
        c = rng.randrange(m)
        if m > n and r == n - 1 and c > r:
            continue
        if n > m and c == m - 1 and r > c:
            continue
        rows[r][c] = val
    if rng.random() < 0.70 and n >= 4 and m >= 4:
        if order == "F":
            r0 = rng.randint(1, max(1, min(n - 3, m - 1)))
            rows[r0][0] = val
            c1 = rng.randint(1, min(m - 2, n - 2))
            r1 = rng.randint(min(n - 1, c1 + r0 + 1), n - 1)
            if r1 - c1 > r0:
                rows[r1][c1] = val
        else:
            c0 = rng.randint(1, max(1, min(m - 3, n - 1)))
            rows[0][c0] = val
            r1 = rng.randint(1, min(n - 2, m - 2))
            c1 = rng.randint(min(m - 1, r1 + c0 + 1), m - 1)
            if c1 - r1 > c0:
                rows[r1][c1] = val
    return {"rows": rows, "order": order, "dtype": dtype}


def _scan_exits_early(rows):
    n = len(rows)
    if n < 2:
        return False
    first_max = 0
    for c, v in enumerate(rows[0]):
        if c > 0 and v != 0:
            first_max = c
    if first_max == 0:
        return False
    for r in range(1, n - 1):
        for c, v in enumerate(rows[r]):
            if v != 0 and c - r > first_max:
                return True
    return False


def applies(p):
    rows = p["rows"]
    if p.get("order", "C") == "F":
        n, m = len(rows), len(rows[0])
        transposed = [[rows[r][c] for r in range(n)] for c in range(m)]
        return _scan_exits_early(transposed)
    return _scan_exits_early(rows)


def workaround(p):
    import numpy as np

    rows = p["rows"]
    dtype = p.get("dtype", "float64")
    order = p.get("order", "C")
    if order == "NC":
        base = np.asarray(rows, dtype=dtype, order="C")
        padded = np.zeros((base.shape[0] * 2, base.shape[1] * 2), dtype=dtype)
        padded[::2, ::2] = base
        a = padded[::2, ::2]
    else:
        a = np.asarray(rows, dtype=dtype, order=order)
    r, c = np.nonzero(a)
    if r.size == 0:
        return [0, 0]
    lower = int(max(0, (r - c).max()))
    upper = int(max(0, (c - r).max()))
    return [lower, upper]
