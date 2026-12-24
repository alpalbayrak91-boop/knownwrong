"""Lyapunov and Sylvester solvers ignore real Schur 2x2 blocks when mixed with complex dtypes."""


def cases():
    a10 = [[-0.25 if i == j else 0.0 for j in range(10)] for i in range(10)]
    a10[0][0], a10[0][1], a10[1][0], a10[1][1] = 0.2, 0.5, -0.5, 0.2
    q10 = [[1.0 if i == j else 0.0 for j in range(10)] for i in range(10)]

    a9 = [row[:9] for row in a10[:9]]
    q9 = [row[:9] for row in q10[:9]]

    return [
        ("discrete bilinear, real a with non-real eigenvalues and complex q", True,
         {"fn": "discrete", "a": [[0.0, 0.5], [-0.5, 0.0]], "dt_a": "float64",
          "q": [[1.0, 0.2 + 0.3j], [0.2 - 0.3j, 2.0]], "dt_q": "complex128", "method": "bilinear"}),
        ("discrete default method=None at n=10 selects bilinear and fails", True,
         {"fn": "discrete", "a": a10, "dt_a": "float64", "q": q10, "dt_q": "complex128", "method": None}),
        ("continuous Lyapunov, int64 a with non-real eigenvalues and complex128 q (zero imag)", True,
         {"fn": "continuous", "a": [[-1, 2], [-2, -1]], "dt_a": "int64",
          "q": [[1.0, 0.5], [0.5, 2.0]], "dt_q": "complex128"}),
        ("solve_lyapunov alias, float32 a with non-real eigenvalues and complex64 q", True,
         {"fn": "lyapunov_alias", "a": [[-1.0, 1.5], [-1.5, -1.0]], "dt_a": "float32",
          "q": [[1.0, 0.25j], [-0.25j, 1.5]], "dt_q": "complex64"}),
        ("Sylvester 2x3, real a with non-real eigenvalues, complex b, and REAL q", True,
         {"fn": "sylvester", "a": [[-1.0, 2.0], [-2.0, -1.0]], "dt_a": "float64",
          "b": [[-2.0 + 0.25j, 0.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, -4.0]], "dt_b": "complex128",
          "q": [[1.0, 0.5, -0.5], [0.0, 1.0, 0.25]], "dt_q": "float64"}),
        ("Sylvester 2x3, complex a, real b with non-real eigenvalues, and REAL q", True,
         {"fn": "sylvester", "a": [[-2.0 + 0.5j, 0.0], [0.0, -3.0]], "dt_a": "complex128",
          "b": [[-1.0, 1.5, 0.0], [-1.5, -1.0, 0.0], [0.0, 0.0, -2.0]], "dt_b": "float64",
          "q": [[1.0, 0.5, -0.5], [0.0, 1.0, 0.25]], "dt_q": "float64"}),
        ("near miss: discrete default method=None at n=9 uses direct solver", False,
         {"fn": "discrete", "a": a9, "dt_a": "float64", "q": q9, "dt_q": "complex128", "method": None}),
        ("near miss: continuous Lyapunov, real a with ALL REAL eigenvalues and complex q", False,
         {"fn": "continuous", "a": [[-1.5, 0.5], [0.0, -0.5]], "dt_a": "float64",
          "q": [[1.0, 0.2 + 0.3j], [0.2 - 0.3j, 2.0]], "dt_q": "complex128"}),
        ("near miss: discrete bilinear, complex-dtype a and real-dtype q", False,
         {"fn": "discrete", "a": [[0.0, 0.5], [-0.5, 0.0]], "dt_a": "complex128",
          "q": [[1.0, 0.2], [0.2, 2.0]], "dt_q": "float64", "method": "bilinear"}),
        ("near miss: Sylvester with real a (all real eigenvalues), complex b, real q", False,
         {"fn": "sylvester", "a": [[-1.5, 0.5], [0.0, -0.5]], "dt_a": "float64",
          "b": [[-2.0 + 0.25j, 0.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, -4.0]], "dt_b": "complex128",
          "q": [[1.0, 0.5, -0.5], [0.0, 1.0, 0.25]], "dt_q": "float64"}),
    ]


def observed(p):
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
        x = solve_discrete_lyapunov(a, q, method=p.get("method"))
        a64, q64, x64 = a.astype(np.complex128), q.astype(np.complex128), x.astype(np.complex128)
        ah = np.swapaxes(a64.conj(), -1, -2)
        res = a64 @ x64 @ ah - x64 + q64
        low_prec = p["dt_a"] in ("float32", "complex64") or p["dt_q"] in ("float32", "complex64")
    elif fn in ("continuous", "lyapunov_alias"):
        solver = solve_continuous_lyapunov if fn == "continuous" else solve_lyapunov
        x = solver(a, q)
        a64, q64, x64 = a.astype(np.complex128), q.astype(np.complex128), x.astype(np.complex128)
        ah = np.swapaxes(a64.conj(), -1, -2)
        res = a64 @ x64 + x64 @ ah - q64
        low_prec = p["dt_a"] in ("float32", "complex64") or p["dt_q"] in ("float32", "complex64")
    else:
        b = np.asarray(p["b"], dtype=np.dtype(p["dt_b"]))
        x = solve_sylvester(a, b, q)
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


def expected(p):
    return 0.0


def same(a, b):
    return abs(a - b) <= 1e-8
