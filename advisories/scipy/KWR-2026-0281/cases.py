"""Balanced descriptor Riccati solves return wrong X when D1 e D1^-1 != e and asymmetry stays under 10%."""


def cases():
    base = {
        "a": [[3.0, -3.0], [-1.0, -1.0]],
        "b": [[3.0], [-2.0]],
        "q": [[1.0, 0.0], [0.0, 1.0]],
        "r": [[1.0]],
        "e": [[1.0, -2.0], [0.0, 100.0]],
        "s": None,
        "dtype": "float64",
    }
    return [
        ("CARE with non-commuting descriptor and balancing", True,
         dict(base, solver="care", balanced=True)),
        ("DARE with non-commuting descriptor and balancing", True,
         dict(base, solver="dare", balanced=True)),
        ("CARE float32 with non-commuting descriptor and balancing", True,
         dict(base, solver="care", balanced=True, dtype="float32")),
        ("CARE complex128 with cross-term s and non-commuting e", True,
         {
             "a": [[3.0 + 0.25j, -3.0], [-1.0, -1.0 - 0.125j]],
             "b": [[3.0 + 0.5j], [-2.0]],
             "q": [[1.0, 0.0], [0.0, 1.0]],
             "r": [[1.0]],
             "e": [[1.0, -2.0 + 1.0j], [0.0, 100.0]],
             "s": [[0.25], [-0.125]],
             "dtype": "complex128",
             "solver": "care",
             "balanced": True,
         }),
        ("CARE near miss: diagonal e=[[1,0],[0,64]] commutes with non-identity balancing", False,
         {
             "a": [[-2.0, 0.0], [0.0, -192.0]],
             "b": [[1.0], [1.0]],
             "q": [[1.0, 0.0], [0.0, 4096.0]],
             "r": [[1.0]],
             "e": [[1.0, 0.0], [0.0, 64.0]],
             "s": None,
             "dtype": "float64",
             "solver": "care",
             "balanced": True,
         }),
        ("CARE near miss: lower-triangular e=[[100,0],[-2,1]] yields identity state balancing", False,
         dict(base, solver="care", balanced=True, e=[[100.0, 0.0], [-2.0, 1.0]])),
        ("CARE near miss: balancing disabled", False,
         dict(base, solver="care", balanced=False)),
        ("DARE near miss: balancing disabled", False,
         dict(base, solver="dare", balanced=False)),
        ("CARE near miss: no descriptor matrix", False,
         dict(base, solver="care", balanced=True, e=None)),
    ]


def observed(p):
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
    x = fn(a, b, q, r, e=e, s=s, balanced=p["balanced"])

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


def expected(p):
    return 0.0


def same(a, b):
    return abs(a - b) <= 1e-8
