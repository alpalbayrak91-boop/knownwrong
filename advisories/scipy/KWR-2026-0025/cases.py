"""scipy.signal.lsim (and impulse/step, which delegate to it) truncates fractional
state values and corrupts outputs when the state matrix A has an integer dtype."""


def cases():
    return [
        ("int A, diagonal decay", True,
         {"A": [[-1, 0], [0, -1]], "B": [[0], [1]], "C": [0, 0], "D": None,
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0, 1.0], "dtype": "int64", "use_ss": False}),
        ("int A, single state, single positive time step", True,
         {"A": [[-2]], "B": [[1]], "C": [1], "D": None,
          "T": [0.5], "X0": [1.0], "dtype": "int64", "use_ss": False}),
        ("int A, coupled states", True,
         {"A": [[0, 1], [-1, 0]], "B": [[0], [0]], "C": [1, 0], "D": None,
          "T": [0.0, 0.5, 1.0, 1.5], "X0": [1.0, 0.0], "dtype": "int64", "use_ss": False}),
        ("StateSpace with int A", True,
         {"A": [[-1, 0], [0, -1]], "B": [[0], [1]], "C": [1, 0], "D": [[0]],
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0, 1.0], "dtype": "int64", "use_ss": True}),
        ("impulse with int A corrupts output", True,
         {"fn": "impulse", "A": [[-1, 0], [0, -1]], "B": [[1], [1]], "C": [1, 1], "D": [[0]],
          "T": [0.0, 0.25, 0.5, 0.75], "X0": [0.0, 0.0], "dtype": "int64", "use_ss": False}),
        ("step with int A corrupts output", True,
         {"fn": "step", "A": [[-1, 0], [0, -1]], "B": [[1], [1]], "C": [1, 1], "D": [[0]],
          "T": [0.0, 0.25, 0.5, 0.75], "X0": [0.0, 0.0], "dtype": "int64", "use_ss": True}),
        ("float32 A, diagonal decay", False,
         {"A": [[-1.0, 0.0], [0.0, -1.0]], "B": [[0], [1]], "C": [0, 0], "D": None,
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0, 1.0], "dtype": "float32", "use_ss": False}),
        ("int A, zero initial state", False,
         {"A": [[-1, 0], [0, -1]], "B": [[0], [1]], "C": [1, 0], "D": None,
          "T": [0.0, 0.5, 1.0], "X0": [0.0, 0.0], "dtype": "int64", "use_ss": False}),
        ("int A, nilpotent exact integer trajectory", False,
         {"A": [[0, 1], [0, 0]], "B": [[0], [0]], "C": [1, 1], "D": None,
          "T": [0.0, 1.0, 2.0], "X0": [2.0, -3.0], "dtype": "int64", "use_ss": False}),
    ]


def _matvec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def _expm(A, t):
    n = len(A)
    M = [[A[i][j] * t for j in range(n)] for i in range(n)]
    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    term = [row[:] for row in result]
    for k in range(1, 35):
        term = [[sum(term[i][m] * M[m][j] for m in range(n)) / k for j in range(n)]
                for i in range(n)]
        for i in range(n):
            for j in range(n):
                result[i][j] += term[i][j]
    return result


def _exact_states(p):
    fn = p.get("fn", "lsim")
    A, B, T = p["A"], p["B"], p["T"]
    n = len(A)
    b_col = [float(B[i][0]) for i in range(n)]
    if fn == "impulse":
        x_init = [float(p["X0"][i]) + b_col[i] for i in range(n)] if "X0" in p else b_col
        # scipy.signal.impulse sets initial state to B[:, 0] when X0 is None
        x_init = b_col
        return [_matvec(_expm(A, t), x_init) for t in T]
    if fn == "step":
        # Augmented matrix [[A, b], [0, 0]] integrates dx/dt = A x + b with x(0) = X0
        aug = [ [float(A[i][j]) for j in range(n)] + [b_col[i]] for i in range(n) ]
        aug.append([0.0] * (n + 1))
        x0_aug = [float(v) for v in p["X0"]] + [1.0]
        return [_matvec(_expm(aug, t), x0_aug)[:n] for t in T]
    return [_matvec(_expm(A, t), p["X0"]) for t in T]


def expected(p):
    fn = p.get("fn", "lsim")
    states = _exact_states(p)
    if fn in ("impulse", "step"):
        C = p["C"][0] if isinstance(p["C"][0], list) else p["C"]
        d0 = 0.0 if (p["D"] is None or fn == "impulse") else float(p["D"][0][0])
        return [[sum(C[j] * row[j] for j in range(len(C))) + d0] for row in states]
    return states


def observed(p):
    import numpy as np
    from scipy.signal import lsim, impulse, step, StateSpace

    dt = getattr(np, p.get("dtype", "float64")) if "dtype" in p else None
    A = np.array(p["A"], dtype=dt) if dt is not None else np.array(p["A"])
    B = np.array(p["B"])
    C = np.array(p["C"])
    D = np.zeros((1, 1), dtype=int) if (p["D"] is None and p.get("fn") in ("impulse", "step")) else (
        None if p["D"] is None else np.array(p["D"])
    )
    T = np.array(p["T"])
    X0 = np.array(p["X0"])
    sys = StateSpace(A, B, C, D) if p.get("use_ss", False) else (A, B, C, D)
    fn = p.get("fn", "lsim")
    if fn == "impulse":
        _, yout = impulse(sys, T=T)
        return np.asarray(yout, dtype=float).reshape(len(T), 1).tolist()
    if fn == "step":
        _, yout = step(sys, X0=X0, T=T)
        return np.asarray(yout, dtype=float).reshape(len(T), 1).tolist()
    _, _, xout = lsim(sys, U=None, T=T, X0=X0)
    return np.asarray(xout, dtype=float).reshape(len(T), len(p["A"])).tolist()


def same(a, b):
    # Allows 1e-5 relative tolerance so float32 state arrays on 1.17.1 (promoted to float64 in 1.18.0)
    # are not confused with integer truncation (~0.1 to 1.0 error).
    if len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            return False
        for u, v in zip(row_a, row_b):
            if abs(u - v) > 1e-5 * max(1.0, abs(v)):
                return False
    return True
