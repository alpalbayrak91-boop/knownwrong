import math
import random


def _matmul(a, b):
    p, q, r = len(a), len(a[0]), len(b[0])
    return [[sum(a[i][k] * b[k][j] for k in range(q)) for j in range(r)] for i in range(p)]


def _draw_single(rng: random.Random, solver: str, dtype: str, m: int, n: int, use_s: bool):
    is_cplx = dtype.startswith("complex")

    def rval(lo, hi):
        re = rng.randint(int(lo * 8), int(hi * 8)) / 8.0
        if not is_cplx:
            return re
        im = rng.randint(-2, 2) / 8.0
        return complex(re, im)

    a_stab = [[0j if is_cplx else 0.0] * m for _ in range(m)]
    for i in range(m):
        if solver == "care":
            d = -rng.choice([1.5, 2.0, 2.5, 3.5])
            a_stab[i][i] = complex(d, rng.choice([-0.25, 0.0, 0.25])) if is_cplx else d
        else:
            d = rng.choice([-0.375, -0.25, 0.25, 0.375])
            a_stab[i][i] = complex(d, rng.choice([-0.125, 0.0, 0.125])) if is_cplx else d
        for j in range(m):
            if i != j:
                lim = 0.375 if solver == "care" else 0.125
                a_stab[i][j] = rval(-lim, lim)

    b = [[rval(-1.5, 1.5) for _ in range(n)] for _ in range(m)]
    if abs(b[0][0]) < 0.25:
        b[0][0] = (1.0 + 0j) if is_cplx else 1.0

    r = [[0j if is_cplx else 0.0] * n for _ in range(n)]
    for i in range(n):
        d = rng.choice([1.5, 2.0, 3.0])
        r[i][i] = complex(d, 0.0) if is_cplx else d
        for j in range(i + 1, n):
            v = rval(-0.25, 0.25)
            r[i][j] = v
            r[j][i] = v.conjugate() if is_cplx else v

    q = [[0j if is_cplx else 0.0] * m for _ in range(m)]
    for i in range(m):
        d = rng.choice([1.5, 2.0, 4.0])
        q[i][i] = complex(d, 0.0) if is_cplx else d
        for j in range(i + 1, m):
            v = rval(-0.25, 0.25)
            q[i][j] = v
            q[j][i] = v.conjugate() if is_cplx else v

    s = [[rval(-0.125, 0.125) for _ in range(n)] for _ in range(m)] if use_s else None

    e_mode = rng.choice(["none", "diag", "nondiag", "nondiag"])
    if e_mode == "none":
        return a_stab, b, q, r, None, s

    e = [[0j if is_cplx else 0.0] * m for _ in range(m)]
    for i in range(m):
        d = rng.choice([1.0, 2.0, 16.0, 64.0])
        e[i][i] = complex(d, 0.0) if is_cplx else d
    if e_mode == "nondiag" and m >= 2:
        for i in range(m):
            for j in range(m):
                if i != j and rng.random() < 0.6:
                    v = rng.choice([-1.5, -1.0, -0.5, 0.5, 1.0, 1.5])
                    e[i][j] = complex(v, rng.choice([-0.25, 0.0, 0.25])) if is_cplx else v
        if all(e[i][j] == 0 for i in range(m) for j in range(m) if i != j):
            e[0][1] = (-1.0 + 0.25j) if is_cplx else -1.0

    a = _matmul(a_stab, e)
    return a, b, q, r, e, s


def sample(rng: random.Random):
    solver = rng.choice(["care", "dare"])
    dtype = rng.choice(["float64", "complex128", "float32", "complex64"])
    m = rng.choice([1, 2, 2, 3, 3])
    n = rng.choice([1, 2])
    balanced = rng.choice([True, True, True, False])
    use_s = rng.random() < 0.3
    a, b, q, r, e, s = _draw_single(rng, solver, dtype, m, n, use_s)
    return {
        "solver": solver,
        "dtype": dtype,
        "a": a,
        "b": b,
        "q": q,
        "r": r,
        "e": e,
        "s": s,
        "balanced": balanced,
    }


def _dgebal_scale(mat):
    n = len(mat)
    scale = [1.0] * n
    sclfac = 2.0
    factor = 0.95
    sfmin1 = 2.2250738585072014e-308 / 2.220446049250313e-16
    sfmax1 = 1.0 / sfmin1
    sfmin2 = sfmin1 * sclfac
    sfmax2 = 1.0 / sfmin2
    work = [list(row) for row in mat]
    noconv = True
    while noconv:
        noconv = False
        for i in range(n):
            c = math.sqrt(sum(work[j][i] * work[j][i] for j in range(n) if j != i))
            r = math.sqrt(sum(work[i][j] * work[i][j] for j in range(n) if j != i))
            if c == 0.0 or r == 0.0:
                continue
            ca = max((abs(work[j][i]) for j in range(n)), default=0.0)
            ra = max((abs(work[i][j]) for j in range(n)), default=0.0)
            g = r / sclfac
            f = 1.0
            s = c + r
            while c < g and max(f, c, ca) < sfmax2 and min(r, g, ra) > sfmin2:
                f *= sclfac
                c *= sclfac
                ca *= sclfac
                r /= sclfac
                g /= sclfac
                ra /= sclfac
            g = c / sclfac
            while g >= r and max(r, ra) < sfmax2 and min(f, c, g, ca) > sfmin2:
                f /= sclfac
                c /= sclfac
                g /= sclfac
                ca /= sclfac
                r *= sclfac
                ra *= sclfac
            if (c + r) >= factor * s:
                continue
            if f < 1.0 and scale[i] < 1.0 and f * scale[i] <= sfmin1:
                continue
            if f > 1.0 and scale[i] > 1.0 and scale[i] >= sfmax1 / f:
                continue
            noconv = True
            scale[i] *= f
            for j in range(n):
                work[i][j] /= f
            for j in range(n):
                work[j][i] *= f
    return scale


def applies(p):
    if p["e"] is None or not p.get("balanced", True):
        return False
    a, b, q, r, e, s = p["a"], p["b"], p["q"], p["r"], p["e"], p.get("s")
    m = len(a)
    if m < 2 or all(e[i][j] == 0 for i in range(m) for j in range(m) if i != j):
        return False
    n = len(r)
    sz = 2 * m + n
    pencil_mag = [[0.0] * sz for _ in range(sz)]
    for i in range(m):
        for j in range(m):
            if i != j:
                pencil_mag[i][j] = abs(a[i][j]) + abs(e[i][j])
                pencil_mag[m + i][m + j] = abs(a[j][i]) + abs(e[j][i])
        for j in range(m):
            pencil_mag[m + i][j] = abs(q[i][j])
        for k in range(n):
            pencil_mag[i][2 * m + k] = abs(b[i][k])
            pencil_mag[2 * m + k][m + i] = abs(b[i][k])
            if s is not None:
                pencil_mag[m + i][2 * m + k] = abs(s[i][k])
                pencil_mag[2 * m + k][i] = abs(s[i][k])
    for k1 in range(n):
        for k2 in range(n):
            if k1 != k2:
                pencil_mag[2 * m + k1][2 * m + k2] = abs(r[k1][k2])
    sca = _dgebal_scale(pencil_mag)
    if all(abs(x - 1.0) <= 1e-8 + 1e-5 for x in sca):
        return False
    logs = [math.log2(x) for x in sca]
    s_exp = [round((logs[m + i] - logs[i]) / 2.0) for i in range(m)]
    return any(e[i][j] != 0 and s_exp[i] != s_exp[j] for i in range(m) for j in range(m) if i != j)


def workaround(p):
    import numpy as np
    from scipy.linalg import solve_continuous_are, solve_discrete_are

    dt = np.dtype(p.get("dtype", "float64"))
    a = np.asarray(p["a"], dtype=dt)
    b = np.asarray(p["b"], dtype=dt)
    q = np.asarray(p["q"], dtype=dt)
    r = np.asarray(p["r"], dtype=dt)
    e = None if p["e"] is None else np.asarray(p["e"], dtype=dt)
    s = None if p.get("s") is None else np.asarray(p["s"], dtype=dt)
    fn = solve_continuous_are if p["solver"] == "care" else solve_discrete_are
    x = fn(a, b, q, r, e=e, s=s, balanced=False)

    c_dt = np.complex128 if np.iscomplexobj(a) else np.float64
    a64 = a.astype(c_dt)
    b64 = b.astype(c_dt)
    q64 = q.astype(c_dt)
    r64 = r.astype(c_dt)
    x64 = x.astype(c_dt)
    ee = np.broadcast_to(np.eye(a64.shape[-1], dtype=c_dt), a64.shape) if e is None else e.astype(c_dt)
    ss = np.zeros_like(b64) if s is None else s.astype(c_dt)
    ah = np.swapaxes(a64.conj(), -1, -2)
    bh = np.swapaxes(b64.conj(), -1, -2)
    eh = np.swapaxes(ee.conj(), -1, -2)
    sh = np.swapaxes(ss.conj(), -1, -2)

    if p["solver"] == "care":
        g1 = eh @ x64 @ b64 + ss
        g2 = bh @ x64 @ ee + sh
        residual = ah @ x64 @ ee + eh @ x64 @ a64 - g1 @ np.linalg.solve(r64, g2) + q64
        scale = max(1.0, float(np.max(np.abs(q64))), float(np.max(np.abs(eh @ x64 @ a64))))
    else:
        g1 = ah @ x64 @ b64 + ss
        g2 = bh @ x64 @ a64 + sh
        residual = ah @ x64 @ a64 - eh @ x64 @ ee - g1 @ np.linalg.solve(r64 + bh @ x64 @ b64, g2) + q64
        scale = max(1.0, float(np.max(np.abs(q64))), float(np.max(np.abs(eh @ x64 @ ee))))
    err = float(np.max(np.abs(residual))) / scale
    if dt in (np.dtype("float32"), np.dtype("complex64")) and err <= 1e-4:
        return 0.0
    return err
