import random


def sample(rng: random.Random):
    n = rng.choice([3, 4, 5])
    dtype = rng.choice(["float64", "complex128", "float32", "complex64", "int64", "int32"])
    is_cplx = dtype.startswith("complex")
    is_int = dtype in ("int64", "int32")
    lower = rng.choice([True, False])
    return_rank = rng.choice([False, True])
    tol_mode = rng.choice(["default", "default", "default", "rtol", "atol"])
    if tol_mode == "rtol":
        rtol = 1e-4 if dtype in ("float32", "complex64") else 1e-11
        atol = None
    elif tol_mode == "atol":
        rtol = None
        atol = 1e-4 if dtype in ("float32", "complex64") else 1e-11
    else:
        rtol = None
        atol = None

    mode = rng.choice(["laplacian", "gram", "nonsingular", "nonsingular", "zero"])
    if mode == "zero":
        z = 0j if is_cplx else (0 if is_int else 0.0)
        a = [[z] * n for _ in range(n)]
        true_rank = 0
    elif mode == "laplacian":
        a = [[0j if is_cplx else (0 if is_int else 0.0)] * n for _ in range(n)]
        phases = [rng.choice([1.0, -1.0, 1.0j, -1.0j]) if is_cplx else 1 for _ in range(n)]
        scale = rng.choice([1, 2, 3]) if is_int else rng.choice([0.25, 1.0, 2.5, 4.0])
        for i in range(n - 1):
            w = scale * rng.choice([1, 2])
            a[i][i] += w
            a[i + 1][i + 1] += w
            off = -w * phases[i] * (phases[i + 1].conjugate() if is_cplx else phases[i + 1])
            a[i][i + 1] += off
            a[i + 1][i] += off.conjugate() if is_cplx else off
        if rng.random() < 0.5:
            w = scale * rng.choice([1, 2])
            a[0][0] += w
            a[n - 1][n - 1] += w
            off = -w * phases[0] * (phases[n - 1].conjugate() if is_cplx else phases[n - 1])
            a[0][n - 1] += off
            a[n - 1][0] += off.conjugate() if is_cplx else off
        true_rank = _exact_rank(a)
    elif mode == "gram":
        r_cols = n - 1
        b = [
            [
                (complex(rng.choice([-2.0, -1.0, 1.0, 2.0]), rng.choice([-1.0, 0.0, 1.0]))
                 if is_cplx else (rng.choice([-2, -1, 1, 2]) if is_int else float(rng.choice([-2, -1, 1, 2]))))
                for _ in range(r_cols)
            ]
            for _ in range(n)
        ]
        a = [
            [
                sum(b[i][k] * (b[j][k].conjugate() if is_cplx else b[j][k]) for k in range(r_cols))
                for j in range(n)
            ]
            for i in range(n)
        ]
        true_rank = _exact_rank(a)
    else:
        a = [[0j if is_cplx else (0 if is_int else 0.0)] * n for _ in range(n)]
        for i in range(n):
            dval = rng.choice([6, 7, 8]) if is_int else round(rng.uniform(4.5, 7.5), 2)
            a[i][i] = complex(dval, 0.0) if is_cplx else dval
            for j in range(i + 1, n):
                if is_int:
                    re = rng.choice([-1, 0, 1])
                    a[i][j] = re
                    a[j][i] = re
                else:
                    re = round(rng.uniform(-0.6, 0.6), 2)
                    im = round(rng.uniform(-0.5, 0.5), 2) if is_cplx else 0.0
                    a[i][j] = complex(re, im) if is_cplx else re
                    a[j][i] = complex(re, -im) if is_cplx else re
        true_rank = n

    return {
        "a": a,
        "dtype": dtype,
        "lower": lower,
        "return_rank": return_rank,
        "rtol": rtol,
        "atol": atol,
        "true_rank": true_rank,
    }


def _exact_rank(mat):
    n = len(mat)
    m = [[complex(v) for v in row] for row in mat]
    r = 0
    for col in range(n):
        piv = max(range(r, n), key=lambda i: abs(m[i][col]))
        if abs(m[piv][col]) <= 1e-9:
            continue
        m[r], m[piv] = m[piv], m[r]
        d = m[r][col]
        for j in range(col, n):
            m[r][j] /= d
        for i in range(n):
            if i != r:
                f = m[i][col]
                for j in range(col, n):
                    m[i][j] -= f * m[r][j]
        r += 1
    return r


def applies(p):
    if p.get("rtol") is not None or p.get("atol") is not None:
        return False
    n = len(p["a"])
    rk = p.get("true_rank", _exact_rank(p["a"]))
    return 0 < rk < n


def workaround(p):
    import numpy as np
    from scipy.linalg import pinv

    dtype = np.dtype(p["dtype"])
    a = np.array(p["a"], dtype=dtype)
    res = pinv(a, atol=p.get("atol"), rtol=p.get("rtol"), return_rank=p.get("return_rank", False))
    if p.get("return_rank"):
        ap, rk = res
    else:
        ap, rk = res, None
    a64 = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    p64 = ap.astype(np.complex128 if np.iscomplexobj(ap) else np.float64)
    err = max(
        float(np.max(np.abs(a64 @ p64 @ a64 - a64))),
        float(np.max(np.abs(p64 @ a64 @ p64 - p64))),
        float(np.max(np.abs((a64 @ p64) - (a64 @ p64).conj().T))),
        float(np.max(np.abs((p64 @ a64) - (p64 @ a64).conj().T))),
    )
    if rk is not None:
        true_rk = int(p["true_rank"]) if "true_rank" in p else _exact_rank(p["a"])
        err = max(err, float(abs(int(rk) - true_rk)))
    return err
