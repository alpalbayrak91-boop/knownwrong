"""scipy.signal.lsim truncates fractional state values when A has an integer dtype."""


def cases():
    return [
        ("int A, diagonal decay", True,
         {"A": [[-1, 0], [0, -1]], "B": [[0], [1]], "C": [0, 0], "D": None,
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0, 1.0], "dtype": "int64", "use_ss": False}),
        ("int A, single state", True,
         {"A": [[-2]], "B": [[1]], "C": [1], "D": None,
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0], "dtype": "int64", "use_ss": False}),
        ("int A, coupled states", True,
         {"A": [[0, 1], [-1, 0]], "B": [[0], [0]], "C": [1, 0], "D": None,
          "T": [0.0, 0.5, 1.0, 1.5], "X0": [1.0, 0.0], "dtype": "int64", "use_ss": False}),
        ("StateSpace with int A", True,
         {"A": [[-1, 0], [0, -1]], "B": [[0], [1]], "C": [1, 0], "D": [[0]],
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0, 1.0], "dtype": "int64", "use_ss": True}),
        ("int8 A, zero matrix with fractional X0", True,
         {"A": [[0, 0], [0, 0]], "B": [[0], [0]], "C": [1, 1], "D": None,
          "T": [0.0, 0.5, 1.0], "X0": [0.5, 1.5], "dtype": "int8", "use_ss": False}),
        ("float A, diagonal decay", False,
         {"A": [[-1.0, 0.0], [0.0, -1.0]], "B": [[0], [1]], "C": [0, 0], "D": None,
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0, 1.0], "dtype": "float64", "use_ss": False}),
        ("float A, single state", False,
         {"A": [[-2.0]], "B": [[1]], "C": [1], "D": None,
          "T": [0.0, 0.25, 0.5, 0.75, 1.0], "X0": [1.0], "dtype": "float64", "use_ss": False}),
        ("float A, coupled states", False,
         {"A": [[0.0, 1.0], [-1.0, 0.0]], "B": [[0], [0]], "C": [1, 0], "D": None,
          "T": [0.0, 0.5, 1.0, 1.5], "X0": [1.0, 0.0], "dtype": "float64", "use_ss": False}),
        ("int A, exactly integral trajectory", False,
         {"A": [[0, 0], [0, 0]], "B": [[0], [0]], "C": [1, 1], "D": None,
          "T": [0.0, 0.5, 1.0], "X0": [2.0, -3.0], "dtype": "int64", "use_ss": False}),
    ]


def _matvec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def _expm(A, t):
    n = len(A)
    M = [[A[i][j] * t for j in range(n)] for i in range(n)]
    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    term = [row[:] for row in result]
    for k in range(1, 31):
        term = [[sum(term[i][m] * M[m][j] for m in range(n)) / k for j in range(n)]
                for i in range(n)]
        for i in range(n):
            for j in range(n):
                result[i][j] += term[i][j]
    return result


def expected(p):
    A, T, X0 = p["A"], p["T"], p["X0"]
    return [_matvec(_expm(A, t), X0) for t in T]


def observed(p):
    import numpy as np
    from scipy.signal import lsim, StateSpace

    dt = getattr(np, p.get("dtype", "float64")) if "dtype" in p else None
    A = np.array(p["A"], dtype=dt) if dt is not None else np.array(p["A"])
    B = np.array(p["B"])
    C = np.array(p["C"])
    D = None if p["D"] is None else np.array(p["D"])
    T = np.array(p["T"])
    X0 = np.array(p["X0"])
    sys = StateSpace(A, B, C, D) if p.get("use_ss", False) else (A, B, C, D)
    _, _, xout = lsim(sys, U=None, T=T, X0=X0)
    return xout.tolist()


def same(a, b):
    def rows(x):
        if x and not isinstance(x[0], list):
            return [[v] for v in x]
        return x
    ra, rb = rows(a), rows(b)
    if len(ra) != len(rb):
        return False
    for row_a, row_b in zip(ra, rb):
        if len(row_a) != len(row_b):
            return False
        for u, v in zip(row_a, row_b):
            if abs(u - v) > 1e-9 * max(1.0, abs(v)):
                return False
    return True
