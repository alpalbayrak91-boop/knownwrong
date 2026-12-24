import random


def sample(rng: random.Random):
    n = rng.randint(1, 4)
    fn = rng.choice(["eigh", "eigvalsh"])
    t = rng.choice([1, 2, 2, 3, 3])
    driver = rng.choice([None, "gv", "gvd", "gvx"])
    lower = rng.choice([True, False])
    use_cplx = rng.random() < 0.25
    dtype = rng.choice(["complex64", "complex128"]) if use_cplx else rng.choice(["float32", "float64"])

    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        a[i][i] = round(rng.uniform(1.5, 4.5), 2) * rng.choice([1.0, -1.0])
        for j in range(i + 1, n):
            re = round(rng.uniform(-0.8, 0.8), 2)
            im = round(rng.uniform(-0.6, 0.6), 2) if use_cplx else 0.0
            a[i][j] = complex(re, im) if use_cplx else re
            a[j][i] = complex(re, -im) if use_cplx else re

    if rng.random() < 0.15:
        b = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    elif rng.random() < 0.25:
        diag = [rng.choice([1.5, 2.0, 3.0]) for _ in range(n)]
        b = [[diag[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    else:
        b = [[0.0] * n for _ in range(n)]
        for i in range(n):
            b[i][i] = round(rng.uniform(2.0, 3.5), 2)
            for j in range(i + 1, n):
                re = round(rng.uniform(-0.25, 0.25), 2)
                im = round(rng.uniform(-0.2, 0.2), 2) if use_cplx else 0.0
                b[i][j] = complex(re, im) if use_cplx else re
                b[j][i] = complex(re, -im) if use_cplx else re

    return {"fn": fn, "a": a, "b": b, "type": t, "driver": driver, "lower": lower, "dtype": dtype}


def _is_identity(m):
    n = len(m)
    for i in range(n):
        for j in range(n):
            want = 1.0 if i == j else 0.0
            if abs(m[i][j] - want) > 1e-12:
                return False
    return True


def _is_zero(m):
    return all(abs(x) <= 1e-12 for row in m for x in row)


def _ab_equals_a(a, b):
    n = len(a)
    for i in range(n):
        for j in range(n):
            ab_ij = sum(a[i][k] * b[k][j] for k in range(n))
            if abs(ab_ij - a[i][j]) > 1e-12:
                return False
    return True


def applies(p):
    if p["type"] not in (2, 3) or p.get("b") is None:
        return False
    return not _ab_equals_a(p["a"], p["b"])


def workaround(p):
    import numpy as np
    import scipy.linalg

    dtype = np.dtype(p.get("dtype", "float64"))
    a = np.array(p["a"], dtype=dtype)
    b = np.array(p["b"], dtype=dtype)
    t = p["type"]
    L = scipy.linalg.cholesky(b, lower=True)
    c = L.conj().T @ a @ L
    if p.get("fn", "eigh") == "eigvalsh":
        w = scipy.linalg.eigvalsh(c, lower=p.get("lower", True)).tolist()
        m = a @ b
        tr1 = float(np.trace(m).real)
        tr2 = float(np.trace(m @ m).real)
        return float(max(abs(sum(w) - tr1), abs(sum(x * x for x in w) - tr2) / max(1.0, abs(tr2))))
    w, y = scipy.linalg.eigh(c, lower=p.get("lower", True))
    v = scipy.linalg.solve_triangular(L.conj().T, y, lower=False) if t == 2 else L @ y
    lhs = (a @ b @ v) if t == 2 else (b @ a @ v)
    return float(np.max(np.abs(lhs - v * w)))
