import random


def sample(rng: random.Random):
    n = rng.choice([2, 3, 4])
    fn = rng.choice(["inv", "solve"])
    dtype = rng.choice(["complex128", "complex64", "float64"])
    lower = rng.choice([False, True])
    kind = rng.choice(["sym_spd_h", "sym_spd_h", "sym_indef_h", "diag", "herm", "nonsym"])
    is_cplx = dtype.startswith("complex")

    a = [[0j if is_cplx else 0.0] * n for _ in range(n)]
    if kind == "diag":
        for i in range(n):
            re = rng.choice([2.0, 3.0, -2.0])
            im = rng.choice([1.0, -1.5]) if is_cplx else 0.0
            a[i][i] = complex(re, im) if is_cplx else re
    elif kind == "herm":
        for i in range(n):
            a[i][i] = complex(round(rng.uniform(4.0, 7.0), 2), 0.0) if is_cplx else round(rng.uniform(4.0, 7.0), 2)
            for j in range(i + 1, n):
                re = round(rng.uniform(-1.0, 1.0), 2)
                im = round(rng.uniform(-1.0, 1.0), 2) if is_cplx else 0.0
                a[i][j] = complex(re, im) if is_cplx else re
                a[j][i] = complex(re, -im) if is_cplx else re
    elif kind in ("sym_spd_h", "sym_indef_h"):
        sign = 1.0 if kind == "sym_spd_h" else -1.0
        for i in range(n):
            re = sign * round(rng.uniform(4.5, 7.5), 2)
            im = rng.choice([0.8, -1.2, 1.5]) if is_cplx else 0.0
            a[i][i] = complex(re, im) if is_cplx else re
        for i in range(n):
            for j in range(i + 1, n):
                re = rng.choice([0.5, -0.7, 1.0])
                im = rng.choice([0.6, -0.9, 1.2]) if is_cplx else 0.0
                val = complex(re, im) if is_cplx else re
                a[i][j] = val
                a[j][i] = val
    else:
        for i in range(n):
            for j in range(n):
                re = round(rng.uniform(-2.0, 2.0), 2) + (5.0 if i == j else 0.0)
                im = round(rng.uniform(-1.0, 1.0), 2) if is_cplx else 0.0
                a[i][j] = complex(re, im) if is_cplx else re

    if kind in ("sym_spd_h", "sym_indef_h", "diag"):
        assume_a = rng.choice([None, None, None, "sym", "gen"])
    elif kind == "herm":
        assume_a = rng.choice([None, "her", "gen"])
    else:
        assume_a = rng.choice([None, "gen"])

    p = {"fn": fn, "a": a, "dtype": dtype, "assume_a": assume_a, "lower": lower}
    if fn == "solve":
        if rng.random() < 0.08:
            p["b"] = [0j if is_cplx else 0.0 for _ in range(n)]
        else:
            p["b"] = [
                (complex(round(rng.uniform(-2.0, 2.0), 2), round(rng.uniform(-1.5, 1.5), 2))
                 if is_cplx else round(rng.uniform(-2.0, 2.0), 2)) or (1.0 + 0j if is_cplx else 1.0)
                for _ in range(n)
            ]
    return p


def _hermitian_part_is_posdef(a):
    n = len(a)
    h = [[0j] * n for _ in range(n)]
    for i in range(n):
        h[i][i] = complex(complex(a[i][i]).real, 0.0)
        for j in range(i + 1, n):
            v = complex(a[i][j])
            h[i][j] = v
            h[j][i] = v.conjugate()
    # Cholesky check in pure stdlib: positive real pivots iff H is positive definite.
    l_mat = [[0j] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(l_mat[i][k] * l_mat[j][k].conjugate() for k in range(j))
            if i == j:
                rem = (h[i][i] - s).real
                if rem <= 1e-11:
                    return False
                l_mat[i][j] = complex(rem ** 0.5, 0.0)
            else:
                l_mat[i][j] = (h[i][j] - s) / l_mat[j][j]
    return True


def applies(p):
    if not p["dtype"].startswith("complex") or p.get("assume_a") is not None:
        return False
    if p["fn"] == "solve" and all(abs(complex(v)) == 0.0 for v in p["b"]):
        return False
    a = p["a"]
    n = len(a)
    has_offdiag = False
    is_sym = True
    is_herm = True
    for i in range(n):
        if complex(a[i][i]).imag != 0.0:
            is_herm = False
        for j in range(i + 1, n):
            u, v = complex(a[i][j]), complex(a[j][i])
            if u != 0j or v != 0j:
                has_offdiag = True
            if u != v:
                is_sym = False
            if u != v.conjugate():
                is_herm = False
    if not (has_offdiag and is_sym and not is_herm):
        return False
    return _hermitian_part_is_posdef(a)


def workaround(p):
    import numpy as np
    from scipy.linalg import inv, solve

    dtype = np.dtype(p["dtype"])
    a = np.array(p["a"], dtype=dtype)
    assume_a = p["assume_a"] if p.get("assume_a") is not None else "sym"
    if p["fn"] == "solve":
        b = np.array(p["b"], dtype=dtype)
        y = solve(a, b, assume_a=assume_a, lower=p["lower"])
        return [complex(v) for v in y.tolist()]
    y = inv(a, assume_a=assume_a, lower=p["lower"])
    return [[complex(v) for v in row] for row in y.tolist()]
