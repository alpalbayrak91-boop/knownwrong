"""scipy.signal.ss2tf truncates numerator coefficients when integer inputs produce an integer output array."""


def cases():
    A3 = [[0, 1, 0], [0, 0, 1], [-3, -4, -2]]
    B3 = [[0], [0], [1]]
    C3 = [[5, 1, 0]]
    A2 = [[0, 1], [-2, -3]]
    B2 = [[0], [1]]
    C2 = [[1, 2]]
    return [
        ("issue example, integer inputs", True,
         {"A": A3, "B": B3, "C": C3, "D": [[0]], "input": 0}),
        ("second-order system, integer inputs", True,
         {"A": A2, "B": B2, "C": C2, "D": [[0]], "input": 0}),
        ("issue example selected as second input, integer inputs", True,
         {"A": A3, "B": [[1, 0], [0, 0], [0, 1]], "C": C3,
          "D": [[7, 0]], "input": 1}),
        ("issue example, float inputs", False,
         {"A": [[float(v) for v in row] for row in A3],
          "B": [[float(v) for v in row] for row in B3],
          "C": [[float(v) for v in row] for row in C3],
          "D": [[0.0]], "input": 0}),
        ("second-order system, float inputs", False,
         {"A": [[float(v) for v in row] for row in A2],
          "B": [[float(v) for v in row] for row in B2],
          "C": [[float(v) for v in row] for row in C2],
          "D": [[0.0]], "input": 0}),
        ("issue example selected as second input, float inputs", False,
         {"A": [[float(v) for v in row] for row in A3],
          "B": [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
          "C": [[float(v) for v in row] for row in C3],
          "D": [[7.0, 0.0]], "input": 1}),
    ]


def observed(p):
    from scipy.signal import ss2tf
    num, den = ss2tf(p["A"], p["B"], p["C"], p["D"], input=p["input"])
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
    col = p["input"]

    def charpoly(M):
        # Q starts at I. If Q holds the previous auxiliary matrix, then
        # c_k = -trace(M Q) / k and the next Q is M Q + c_k I.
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
