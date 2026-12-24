"""scipy.signal.ss2tf truncates numerator coefficients when all input matrices are integer-typed."""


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
        ("issue example selected as second input, integer inputs", True,
         {"A": A3, "B": [[1, 0], [0, 0], [0, 1]], "C": C3,
          "D": [[7, 0]], "input": 1, "dtype": "int64"}),
        ("issue example, float inputs", False,
         {"A": A3, "B": B3, "C": C3, "D": [[0]], "input": 0, "dtype": "float64"}),
        ("second-order system, float inputs", False,
         {"A": A2, "B": B2, "C": C2, "D": [[0]], "input": 0, "dtype": "float64"}),
        ("issue example selected as second input, float inputs", False,
         {"A": A3, "B": [[1, 0], [0, 0], [0, 1]], "C": C3,
          "D": [[7, 0]], "input": 1, "dtype": "float64"}),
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
    D = np.asarray(p["D"], dtype=dt_D)
    num, _ = ss2tf(A, B, C, D, input=p.get("input", 0))
    return [float(v) for v in num.ravel()]


def expected(p):
    # For H(s) = C (sI - A)^-1 B + D, the matrix determinant lemma gives
    # num(s) = det(sI - A + B C) + (D - 1) det(sI - A).
    # Compute both characteristic polynomials exactly with Faddeev-LeVerrier.
    from fractions import Fraction

    A = [[Fraction(v) for v in row] for row in p["A"]]
    B = [[Fraction(v) for v in row] for row in p["B"]]
    C = [[Fraction(v) for v in row] for row in p["C"]]
    D = [[Fraction(v) for v in row] for row in p["D"]]
    n = len(A)
    col = p.get("input", 0)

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
    M = [[A[i][j] - B[i][col] * C[0][j] for j in range(n)]
         for i in range(n)]
    num = charpoly(M)
    d = D[0][col]
    return [float(num[i] + (d - 1) * den[i]) for i in range(n + 1)]


def same(a, b):
    # ss2tf computes characteristic polynomials in floating point (float32 when all
    # inputs are float32), whereas expected() is exact. Truncation of an integer
    # coefficient changes a value by ~1.0, so 1e-4 comfortably catches truncation
    # while allowing normal float32/float64 poly() rounding on the fixed release.
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= 1e-4 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))
