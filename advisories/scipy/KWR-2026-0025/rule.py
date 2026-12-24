import random


def sample(rng: random.Random):
    dtype = rng.choice(["int8", "int32", "int64", "float64", "float64"])
    use_ss = rng.choice([False, True])
    kind = rng.choice(["decay", "osc", "zero", "single"])
    if kind == "single":
        A = [[rng.choice([-2, -1, 0])]]
        B = [[1]]
        C = [[1]]
        X0 = [rng.choice([0.5, 1.0, 2.0])]
    elif kind == "zero":
        A = [[0, 0], [0, 0]]
        B = [[0], [0]]
        C = [[1, 1]]
        X0 = [rng.choice([0.5, 1.5, 2.0, -3.0]), rng.choice([0.5, 1.5, 2.0, -3.0])]
    elif kind == "osc":
        A = [[0, 1], [-1, 0]]
        B = [[0], [0]]
        C = [[1, 0]]
        X0 = [1.0, 0.0]
    else:
        A = [[-1, 0], [0, -1]]
        B = [[0], [1]]
        C = [[1, 0]]
        X0 = [1.0, rng.choice([1.0, 0.5])]
    if dtype == "float64":
        A = [[float(v) for v in row] for row in A]
    D = [[0]] if use_ss else rng.choice([None, [[0]]])
    T = [0.0, 0.25, 0.5, 0.75, 1.0]
    return {"A": A, "B": B, "C": C, "D": D, "T": T, "X0": X0, "dtype": dtype, "use_ss": use_ss}


def applies(p):
    if p["dtype"] == "float64":
        return False
    A = p["A"]
    if all(v == 0 for row in A for v in row):
        return any(float(x) != int(float(x)) for x in p["X0"])
    return True


def workaround(p):
    import numpy as np
    from scipy.signal import lsim, StateSpace

    A = np.array(p["A"], dtype=float)
    B = np.array(p["B"])
    C = np.array(p["C"])
    D = None if p["D"] is None else np.array(p["D"])
    T = np.array(p["T"])
    X0 = np.array(p["X0"])
    sys = StateSpace(A, B, C, D) if p["use_ss"] else (A, B, C, D)
    _, _, xout = lsim(sys, U=None, T=T, X0=X0)
    return xout.tolist()
