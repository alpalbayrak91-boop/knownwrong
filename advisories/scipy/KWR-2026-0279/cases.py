"""scipy.signal.ss2tf truncates numerator coefficients when all input matrices use signed integer
(or boolean mixed with signed integer) dtypes on systems with at least two states."""


def cases():
    A3 = [[0, 1, 0], [0, 0, 1], [-3, -4, -2]]
    B3 = [[0], [0], [1]]
    C3 = [[5, 1, 0]]
    A2 = [[0, 1], [-2, -3]]
    B2 = [[0], [1]]
    C2 = [[1, 2]]
    return [
        ("issue example, integer inputs", True,
         {"A": A3, "B": B3, "C": C3, "D": [[0]], "input": 0, "dtype": "int64"}),
        ("second-order system, integer inputs", True,
         {"A": A2, "B": B2, "C": C2, "D": [[0]], "input": 0, "dtype": "int32"}),
        ("scalar Python int D=0", True,
         {"A": A3, "B": B3, "C": C3, "D": 0, "input": 0, "dtype": "int64"}),
        ("mixed bool A with signed integer B, C, D", True,
         {"A": [[0, 1, 1, 1], [0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0]],
          "B": [[1], [0], [3], [1]], "C": [[4, 0, 1, 1]], "D": [[3]],
          "input": 0, "dtype_A": "bool", "dtype_B": "int8", "dtype_C": "int8", "dtype_D": "int64"}),
        ("SIMO two-output integer system", True,
         {"A": A3, "B": B3, "C": [[5, 1, 0], [1, 2, 0]], "D": [[0], [0]], "input": 0, "dtype": "int64"}),
        ("1x1 signed-integer system has exact eigenvalue", False,
         {"A": [[-3]], "B": [[2]], "C": [[4]], "D": [[0]], "input": 0, "dtype": "int32"}),
        ("issue example, float inputs", False,
         {"A": A3, "B": B3, "C": C3, "D": [[0]], "input": 0, "dtype": "float64"}),
        ("second-order system, one float matrix", False,
         {"A": A2, "B": B2, "C": C2, "D": [[0]], "input": 0,
          "dtype_A": "int64", "dtype_B": "int64", "dtype_C": "int64", "dtype_D": "float32"}),
    ]


def observed(p):
    import numpy as np
    from scipy.signal import ss2tf

    dt = p.get("dtype", "int64")
    dt_A = p.get("dtype_A", dt)
    dt_B = p.get("dtype_B", dt)
    dt_C = p.get("dtype_C", dt)
    dt_D = p.get("dtype_D", dt)
    A = np.asarray(p["A"], dtype=dt_A)
    B = np.asarray(p["B"], dtype=dt_B)
    C = np.asarray(p["C"], dtype=dt_C)
    D = p["D"] if isinstance(p["D"], int) else np.asarray(p["D"], dtype=dt_D)
    num, _ = ss2tf(A, B, C, D, input=p.get("input", 0))
    num = np.atleast_2d(num)
    return [[float(v) for v in row] for row in num.tolist()]


def expected(p):
    from fractions import Fraction

    A = [[Fraction(int(v)) for v in row] for row in p["A"]]
    B = [[Fraction(int(v)) for v in row] for row in p["B"]]
    C = [[Fraction(int(v)) for v in row] for row in p["C"]]
    n = len(A)
    col = p.get("input", 0)
    if isinstance(p["D"], int):
        D = [[Fraction(p["D"])] for _ in range(len(C))]
    else:
        D = [[Fraction(int(v)) for v in row] for row in p["D"]]

    def charpoly(M):
        Q = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
        coeffs = [Fraction(1)]
        for k in range(1, n + 1):
            MQ = [[sum(M[i][r] * Q[r][j] for r in range(n))
                   for j in range(n)] for i in range(n)]
            c = -sum(MQ[i][i] for i in range(n)) / k
            coeffs.append(c)
            Q = [[MQ[i][j] + (c if i == j else Fraction(0))
                  for j in range(n)] for i in range(n)]
        return coeffs

    den = charpoly(A)
    out = []
    for r_idx in range(len(C)):
        M = [[A[i][j] - B[i][col] * C[r_idx][j] for j in range(n)] for i in range(n)]
        num = charpoly(M)
        d = D[0][0] if isinstance(p["D"], int) else D[r_idx][col]
        out.append([float(num[i] + (d - 1) * den[i]) for i in range(n + 1)])
    return out


def same(a, b):
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        if not all(abs(x - y) <= 1e-4 * max(1.0, abs(x), abs(y)) for x, y in zip(ra, rb)):
            return False
    return True
