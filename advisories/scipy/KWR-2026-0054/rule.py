import math
from fractions import Fraction
import random


def _make_operator(rng: random.Random, m: int, dtype: str, discrete: bool):
    is_cplx = dtype.startswith("complex")
    is_int = dtype == "int64"
    if discrete and is_int:
        # Discrete Lyapunov requires |eig(A)| != 1; integer nilpotent/zero would have real eig 0,
        # so use float64 instead of int64 for discrete to allow stable |eig| < 1 with non-real pairs
        dtype = "float64"
        is_int = False

    want_nonreal = m >= 2 and rng.random() < 0.65
    if is_cplx:
        mat = [[0j] * m for _ in range(m)]
        for i in range(m):
            re = rng.choice([-0.375, -0.25, 0.25]) if discrete else -rng.choice([1.5, 2.0, 3.0])
            im = rng.choice([-0.5, 0.0, 0.5])
            mat[i][i] = complex(re, im)
            for j in range(i + 1, m):
                mat[i][j] = complex(rng.choice([-0.25, 0.0, 0.25]), rng.choice([-0.25, 0.0, 0.25]))
        return mat, dtype

    # Build quasi-upper-triangular base B with guaranteed stable real or non-real blocks,
    # then conjugate by an exact binary Householder reflection so the matrix is dense!
    b = [[0 if is_int else 0.0] * m for _ in range(m)]
    for i in range(m):
        if is_int:
            b[i][i] = -rng.choice([1, 2, 3])
        elif discrete:
            b[i][i] = rng.choice([-0.5, -0.25, 0.25, 0.5])
        else:
            b[i][i] = -rng.choice([1.5, 2.0, 2.5, 3.0])

    if want_nonreal:
        if is_int:
            d = -rng.choice([1, 2])
            w = rng.choice([1, 2])
            b[0][0], b[1][1] = d, d
            b[0][1], b[1][0] = w, -w
        elif discrete:
            d = rng.choice([-0.25, 0.25])
            w = rng.choice([0.375, 0.5])
            b[0][0], b[1][1] = d, d
            b[0][1], b[1][0] = w, -w
        else:
            d = -rng.choice([1.0, 1.5, 2.0])
            w = rng.choice([1.0, 1.5, 2.0])
            b[0][0], b[1][1] = d, d
            b[0][1], b[1][0] = w, -w
    elif not is_int and m == 2 and rng.random() < 0.25:
        lam = -0.3 if discrete else -2.0
        delta = rng.choice([0.0, 1e-10, 1e-4 if dtype == "float32" else 1e-9])
        k = rng.choice([1.0, 4.0])
        theta = rng.uniform(0.25, 1.25)
        c, sn = math.cos(theta), math.sin(theta)
        jmat = [[lam, k], [0.0, lam + delta]]
        t00 = c * jmat[0][0] + sn * jmat[1][0]
        t01 = c * jmat[0][1] + sn * jmat[1][1]
        t10 = -sn * jmat[0][0] + c * jmat[1][0]
        t11 = -sn * jmat[0][1] + c * jmat[1][1]
        return [[t00 * c + t01 * sn, -t00 * sn + t01 * c], [t10 * c + t11 * sn, -t10 * sn + t11 * c]], dtype
    else:
        for i in range(m):
            for j in range(i + 1, m):
                if j - i <= 2:
                    b[i][j] = rng.choice([-1, 0, 1]) if is_int else rng.choice([-0.5, 0.0, 0.5])

    if not is_int and m >= 2 and rng.random() < 0.7:
        k = 2 if m < 4 else 4
        u = [1.0 if i < k else 0.0 for i in range(m)]
        uu = float(k)  # 2.0 or 4.0 -> 2/uu is 1.0 or 0.5, 100% binary-exact!
        h = [[(1.0 if i == j else 0.0) - (2.0 / uu) * u[i] * u[j] for j in range(m)] for i in range(m)]
        hb = [[sum(h[i][t] * b[t][j] for t in range(m)) for j in range(m)] for i in range(m)]
        b = [[sum(hb[i][t] * h[t][j] for t in range(m)) for j in range(m)] for i in range(m)]

    return b, dtype


def _make_rhs(rng: random.Random, rows: int, cols: int, dtype: str):
    is_cplx = dtype.startswith("complex")
    is_int = dtype == "int64"
    zero_imag = is_cplx and rng.random() < 0.25
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            if is_int:
                row.append(rng.choice([-2, -1, 1, 2]) if i == j else rng.choice([-1, 0, 1]))
            else:
                re = rng.choice([1.0, 1.5, 2.0]) if i == j else rng.choice([-0.5, 0.0, 0.5])
                if is_cplx:
                    im = 0.0 if zero_imag else rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5])
                    row.append(complex(re, im))
                else:
                    row.append(re)
        out.append(row)
    return out


def sample(rng: random.Random):
    fn = rng.choice(["discrete", "continuous", "lyapunov_alias", "sylvester"])
    dtypes = ["float64", "float32", "int64", "complex128", "complex64"]

    if fn == "discrete":
        method = rng.choice([None, "bilinear", "direct"])
        m = rng.choice([1, 2, 3, 9, 10]) if method is None else rng.choice([1, 2, 3, 4])
        dt_a = rng.choice(dtypes)
        dt_q = rng.choice(["complex128", "complex64", "float64", "float32"])
        a, dt_a = _make_operator(rng, m, dt_a, discrete=True)
        q = _make_rhs(rng, m, m, dt_q)
        return {"fn": fn, "a": a, "dt_a": dt_a, "q": q, "dt_q": dt_q, "method": method}

    if fn in ("continuous", "lyapunov_alias"):
        m = rng.choice([1, 2, 3, 4])
        dt_a = rng.choice(dtypes)
        dt_q = rng.choice(dtypes)
        a, dt_a = _make_operator(rng, m, dt_a, discrete=False)
        q = _make_rhs(rng, m, m, dt_q)
        return {"fn": fn, "a": a, "dt_a": dt_a, "q": q, "dt_q": dt_q}

    m = rng.choice([1, 2, 3])
    n = rng.choice([1, 2, 3])
    dt_a = rng.choice(dtypes)
    dt_b = rng.choice(dtypes)
    dt_q = rng.choice(dtypes)
    a, dt_a = _make_operator(rng, m, dt_a, discrete=False)
    b, dt_b = _make_operator(rng, n, dt_b, discrete=False)
    q = _make_rhs(rng, m, n, dt_q)
    return {"fn": fn, "a": a, "dt_a": dt_a, "b": b, "dt_b": dt_b, "q": q, "dt_q": dt_q}


def _has_2x2_schur_risk(a, dt_a="float64"):
    n = len(a)
    if n < 2:
        return False
    if n == 2:
        disc = (a[0][0] - a[1][1]) ** 2 + 4.0 * a[0][1] * a[1][0]
        if disc < -1e-12:
            return True
        norm2 = a[0][0] ** 2 + a[0][1] ** 2 + a[1][0] ** 2 + a[1][1] ** 2
        # Repeated or nearly-equal real eigenvalues of non-normal matrices can form a 2x2 real Schur block
        # when |lambda_1 - lambda_2| <= O(sqrt(k * eps * ||A||)), i.e. disc <= O(eps * ||A||^2).
        tol = 1e-4 if dt_a == "float32" else 1e-12
        return disc <= tol * max(1.0, norm2)
    af = [[Fraction(x) for x in row] for row in a]
    coeffs = [Fraction(1)]
    b = [[Fraction(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        if k == 1:
            b = [row[:] for row in af]
        else:
            prev_c = coeffs[-1]
            bp = [[b[i][j] + (prev_c if i == j else 0) for j in range(n)] for i in range(n)]
            b = [[sum(af[i][t] * bp[t][j] for t in range(n)) for j in range(n)] for i in range(n)]
        coeffs.append(-sum(b[i][i] for i in range(n)) / k)

    def poly_trim(poly):
        if not poly:
            return [Fraction(0)]
        idx = 0
        while idx < len(poly) - 1 and poly[idx] == 0:
            idx += 1
        return poly[idx:]

    def poly_divmod(u, v):
        u = poly_trim(u[:])
        v = poly_trim(v)
        du, dv = len(u) - 1, len(v) - 1
        if du < dv or (len(v) == 1 and v[0] == 0):
            return [Fraction(0)], u
        quo = []
        for idx in range(du - dv + 1):
            c = u[idx] / v[0]
            quo.append(c)
            if c != 0:
                for j in range(dv + 1):
                    u[idx + j] -= c * v[j]
        return poly_trim(quo), poly_trim(u[du - dv + 1:])

    def poly_deriv(poly):
        deg = len(poly) - 1
        return [poly[idx] * (deg - idx) for idx in range(deg)] if deg > 0 else [Fraction(0)]

    def poly_gcd(u, v):
        u, v = poly_trim(u), poly_trim(v)
        while not (len(v) == 1 and v[0] == 0):
            _, rem = poly_divmod(u, v)
            u, v = v, rem
        return [c / u[0] for c in u]

    g = poly_gcd(coeffs, poly_deriv(coeffs))
    if len(g) - 1 >= 1:
        return True
    f0, _ = poly_divmod(coeffs, g)
    deg_sf = len(f0) - 1
    if deg_sf <= 1:
        return False
    chain = [f0, poly_deriv(f0)]
    while len(chain[-1]) > 1:
        _, rem = poly_divmod(chain[-2], chain[-1])
        if len(rem) == 1 and rem[0] == 0:
            break
        chain.append([-c for c in rem])

    def sign_changes(pos_inf):
        signs = []
        for poly in chain:
            s = 1 if poly[0] > 0 else -1
            if not pos_inf and ((len(poly) - 1) % 2 == 1):
                s = -s
            signs.append(s)
        return sum(1 for idx in range(len(signs) - 1) if signs[idx] != signs[idx + 1])

    return (sign_changes(False) - sign_changes(True)) < deg_sf


def _is_all_zero(mat):
    return all(abs(x) == 0.0 for row in mat for x in row)


def applies(p):
    if _is_all_zero(p["q"]):
        return False
    fn = p["fn"]
    is_cplx_a = p["dt_a"].startswith("complex")
    is_cplx_q = p["dt_q"].startswith("complex")

    if fn == "discrete":
        eff_method = p.get("method")
        if eff_method is None:
            eff_method = "bilinear" if len(p["a"]) >= 10 else "direct"
        if eff_method != "bilinear":
            return False
        return (not is_cplx_a) and is_cplx_q and _has_2x2_schur_risk(p["a"], p["dt_a"])

    if fn in ("continuous", "lyapunov_alias"):
        return (not is_cplx_a) and is_cplx_q and _has_2x2_schur_risk(p["a"], p["dt_a"])

    is_cplx_b = p["dt_b"].startswith("complex")
    if not (is_cplx_a or is_cplx_b or is_cplx_q):
        return False
    bad_a = (not is_cplx_a) and _has_2x2_schur_risk(p["a"], p["dt_a"])
    bad_b = (not is_cplx_b) and _has_2x2_schur_risk(p["b"], p["dt_b"])
    return bad_a or bad_b


def workaround(p):
    import numpy as np
    from scipy.linalg import (
        solve_continuous_lyapunov,
        solve_discrete_lyapunov,
        solve_lyapunov,
        solve_sylvester,
    )

    fn = p["fn"]
    a = np.asarray(p["a"], dtype=np.dtype(p["dt_a"]))
    q = np.asarray(p["q"], dtype=np.dtype(p["dt_q"]))

    if fn == "discrete":
        common = np.result_type(a, q)
        x = solve_discrete_lyapunov(a.astype(common), q.astype(common), method=p.get("method"))
        a64, q64, x64 = a.astype(np.complex128), q.astype(np.complex128), x.astype(np.complex128)
        ah = np.swapaxes(a64.conj(), -1, -2)
        res = a64 @ x64 @ ah - x64 + q64
        low_prec = p["dt_a"] in ("float32", "complex64") or p["dt_q"] in ("float32", "complex64")
    elif fn in ("continuous", "lyapunov_alias"):
        common = np.result_type(a, q)
        solver = solve_continuous_lyapunov if fn == "continuous" else solve_lyapunov
        x = solver(a.astype(common), q.astype(common))
        a64, q64, x64 = a.astype(np.complex128), q.astype(np.complex128), x.astype(np.complex128)
        ah = np.swapaxes(a64.conj(), -1, -2)
        res = a64 @ x64 + x64 @ ah - q64
        low_prec = p["dt_a"] in ("float32", "complex64") or p["dt_q"] in ("float32", "complex64")
    else:
        b = np.asarray(p["b"], dtype=np.dtype(p["dt_b"]))
        common = np.result_type(a, b, q)
        x = solve_sylvester(a.astype(common), b.astype(common), q.astype(common))
        a64, b64, q64, x64 = (
            a.astype(np.complex128),
            b.astype(np.complex128),
            q.astype(np.complex128),
            x.astype(np.complex128),
        )
        res = a64 @ x64 + x64 @ b64 - q64
        low_prec = any(p[k] in ("float32", "complex64") for k in ("dt_a", "dt_b", "dt_q"))

    scale = max(1.0, float(np.max(np.abs(q64))))
    err = float(np.max(np.abs(res))) / scale
    if low_prec and err <= 1e-4:
        return 0.0
    return err
