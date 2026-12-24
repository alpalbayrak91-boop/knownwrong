import random

INT_DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32")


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
        return [_matvec(_expm(A, t), b_col) for t in T]
    if fn == "step":
        aug = [[float(A[i][j]) for j in range(n)] + [b_col[i]] for i in range(n)]
        aug.append([0.0] * (n + 1))
        x0_aug = [float(v) for v in p["X0"]] + [1.0]
        return [_matvec(_expm(aug, t), x0_aug)[:n] for t in T]
    return [_matvec(_expm(A, t), p["X0"]) for t in T]


def sample(rng: random.Random):
    fn = rng.choice(["lsim", "lsim", "lsim", "impulse", "step"])
    dtype = rng.choice(["int8", "int16", "int32", "int64", "uint8", "uint16", "float32", "float64"])
    use_ss = rng.choice([False, True])
    n = rng.choice([1, 2, 3])
    is_uint = dtype.startswith("uint")
    kind = rng.choice(["general", "zero_A", "zero_X0", "nilpotent_int_T", "single_T"])
    if is_uint and fn != "lsim":
        fn = "lsim"

    if kind == "zero_A":
        A = [[0 for _ in range(n)] for _ in range(n)]
    elif kind == "nilpotent_int_T":
        A = [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)]
    elif is_uint:
        A = [[1 if j == i + 1 else (rng.choice([0, 1]) if i == j else 0) for j in range(n)] for i in range(n)]
    else:
        A = [[rng.randint(-2, 1) if i == j else rng.choice([-1, 0, 0, 1]) for j in range(n)] for i in range(n)]

    B = [[rng.choice([1, 2]) if fn in ("impulse", "step") else rng.randint(0, 2)] for _ in range(n)]
    C = [1 for _ in range(n)] if fn in ("impulse", "step") else [rng.randint(0 if is_uint else -1, 2) for _ in range(n)]
    D = [[0]] if (use_ss or fn in ("impulse", "step")) else rng.choice([None, [[0]]])

    if fn == "step":
        X0 = [0.0 for _ in range(n)]
    elif kind == "zero_X0":
        X0 = [0.0 for _ in range(n)]
    elif kind == "nilpotent_int_T":
        X0 = [float(rng.randint(0 if is_uint else -2, 3)) for _ in range(n)]
    elif is_uint:
        X0 = [rng.choice([0.0, 0.5, 1.0, 1.5, 2.0]) for _ in range(n)]
    else:
        X0 = [rng.choice([-1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]) for _ in range(n)]

    if kind == "nilpotent_int_T":
        T = rng.choice([[0.0, 1.0, 2.0], [0.0, 1.0]])
    elif kind == "single_T" and fn == "lsim":
        T = [rng.choice([0.0, 0.5])]
    else:
        dt = rng.choice([0.25, 0.5])
        steps = rng.randint(3, 5)
        T = [i * dt for i in range(steps)]

    return {"fn": fn, "A": A, "B": B, "C": C, "D": D, "T": T, "X0": X0, "dtype": dtype, "use_ss": use_ss}


def applies(p):
    if p.get("dtype") not in INT_DTYPES:
        return False
    states = _exact_states(p)
    if any(abs(v - round(v)) > 1e-9 for row in states for v in row):
        return True
    return False


def workaround(p):
    import numpy as np
    from scipy.signal import lsim, impulse, step, StateSpace

    A = np.array(p["A"], dtype=float)
    B = np.array(p["B"])
    C = np.array(p["C"])
    D = np.zeros((1, 1), dtype=float) if (p["D"] is None and p.get("fn") in ("impulse", "step")) else (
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
