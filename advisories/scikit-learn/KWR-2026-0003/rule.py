"""Condition, sampler, and workaround for KWR-2026-0003."""


def sample(rng):
    is_complex = rng.random() < 0.5
    use_rf = rng.random() < 0.25
    normalizer = rng.choice(["auto", "QR", "LU", "none"])
    sparse = rng.random() < 0.25
    random_state = rng.randint(0, 250)

    if use_rf:
        fn = "randomized_range_finder"
        n = rng.choice([2, 3, 4])
        m = rng.randint(n + 1, 6)
        n_components = rng.randint(1, n - 1)
        n_iter = 7
        n_oversamples = 5
        transpose = "auto"
        dtype = rng.choice(["complex128", "complex64"]) if is_complex else rng.choice(["float64", "float32"])
        if dtype in ("float32", "complex64") and normalizer == "none":
            normalizer = "QR"
        rows = [[0j if is_complex else 0.0 for _ in range(n)] for _ in range(m)]
        for c in range(n):
            scale = 25.0 * (n - c) if c < n_components else 0.3 / (c + 1)
            if is_complex:
                rows[c][c] = complex(scale, 0.0)
                rows[(c + 1) % m][c] = complex(0.0, scale) if c < n_components else complex(scale * 0.5, 0.0)
            else:
                rows[c][c] = float(scale)
                rows[(c + 1) % m][c] = float(scale * 0.5)
    else:
        fn = "randomized_svd"
        n = rng.choice([1, 2, 3, 4, 5])
        m = rng.randint(max(2, n), 6)
        n_components = rng.randint(1, min(m, n))
        n_oversamples = rng.choice([min(m, n), min(m, n) + 3, 10])
        n_iter = rng.choice([1, 2, 4, "auto"])
        transpose = rng.choice(["auto", True, False])
        if is_complex:
            dtype = rng.choice(["complex128", "complex64"])
            zero_imag = rng.random() < 0.06
            rows = []
            for _ in range(m):
                row = []
                for _ in range(n):
                    re = float(rng.randint(-4, 4))
                    im = 0.0 if zero_imag else float(rng.randint(-4, 4))
                    row.append(complex(re, im))
                rows.append(row)
            if all(v == 0 for row in rows for v in row):
                rows[0][0] = 1.0 + 1.0j
        else:
            dtype = rng.choice(["float64", "float32"])
            rows = [[float(rng.randint(-4, 4)) for _ in range(n)] for _ in range(m)]
            if all(v == 0.0 for row in rows for v in row):
                rows[0][0] = 1.0

    return {
        "fn": fn,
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
    dt = p.get("dtype")
    if dt is not None:
        return dt in ("complex128", "complex64")
    return any(isinstance(v, complex) for row in p["rows"] for v in row)


def workaround(p):
    import numpy as np
    from scipy import linalg

    dtype_map = {
        "complex128": np.complex128,
        "complex64": np.complex64,
        "float64": np.float64,
        "float32": np.float32,
    }
    default_dt = "complex128" if any(isinstance(v, complex) for row in p["rows"] for v in row) else "float64"
    X = np.array(p["rows"], dtype=dtype_map[p.get("dtype", default_dt)])
    U, s, _ = linalg.svd(X, full_matrices=False)
    k = p["n_components"]
    if p.get("fn", "randomized_svd") == "randomized_range_finder":
        Q = U[:, :k]
        return [float(np.linalg.norm(X - Q @ (Q.conj().T @ X)))]
    return [float(v) for v in s[:k]]
