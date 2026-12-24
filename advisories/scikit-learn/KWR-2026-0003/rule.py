"""Condition, sampler, and workaround for KWR-2026-0003."""


def sample(rng):
    is_complex = rng.random() < 0.5
    n = rng.choice([2, 3])
    m = rng.randint(n + 1, 6)
    n_components = rng.randint(1, n)
    if is_complex:
        dtype = "complex128"
        zero_imag = rng.random() < 0.05
        rows = []
        for _ in range(m):
            row = []
            for _ in range(n):
                re = float(rng.randint(-3, 3))
                im = 0.0 if zero_imag else float(rng.randint(-3, 3))
                row.append(complex(re, im))
            rows.append(row)
        if all(v == 0 for row in rows for v in row):
            rows[0][0] = 1.0 + 1.0j
    else:
        dtype = "float64"
        rows = [[float(rng.randint(-3, 3)) for _ in range(n)] for _ in range(m)]
        if all(v == 0.0 for row in rows for v in row):
            rows[0][0] = 1.0

    normalizer = rng.choice(["auto", "QR", "LU", "none"])
    n_iter = rng.choice([1, 2, 4, "auto"])
    n_oversamples = rng.choice([2, 5, 10])
    transpose = rng.choice(["auto", True, False])
    sparse = rng.random() < 0.25
    random_state = rng.randint(0, 100)
    return {
        "rows": rows,
        "n_components": n_components,
        "dtype": dtype,
        "n_oversamples": n_oversamples,
        "n_iter": n_iter,
        "normalizer": normalizer,
        "transpose": transpose,
        "sparse": sparse,
        "random_state": random_state,
    }


def applies(p):
    return p.get("dtype", "float64") == "complex128"


def workaround(p):
    import numpy as np
    from scipy import linalg

    dtype = np.complex128 if p.get("dtype", "complex128") == "complex128" else np.float64
    X = np.array(p["rows"], dtype=dtype)
    _, s, _ = linalg.svd(X, full_matrices=False)
    return [float(v) for v in s[:p["n_components"]]]
