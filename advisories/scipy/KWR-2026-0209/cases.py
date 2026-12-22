"""scipy.linalg.eigh 1.5.1 ignores type=2/3 and returns type=1 eigenpairs."""


def cases():
    a = [[4.0, 1.0, 0.5],
         [1.0, 3.0, 0.2],
         [0.5, 0.2, 2.0]]
    b = [[2.0, 0.3, 0.0],
         [0.3, 1.5, 0.1],
         [0.0, 0.1, 1.0]]
    diagonal_b = [[2.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.5]]
    identity_b = [[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]]
    return [
        ("type=2, full b", True, {"a": a, "b": b, "type": 2}),
        ("type=3, full b", True, {"a": a, "b": b, "type": 3}),
        ("type=2, diagonal b", True, {"a": a, "b": diagonal_b, "type": 2}),
        ("type=1, full b", False, {"a": a, "b": b, "type": 1}),
        ("type=1, diagonal b", False, {"a": a, "b": diagonal_b, "type": 1}),
        # With b=I all three documented equations coincide, so ignoring type is harmless.
        ("type=2, identity b", False, {"a": a, "b": identity_b, "type": 2}),
    ]


def matmul(x, y):
    return [[sum(x[i][k] * y[k][j] for k in range(len(y)))
             for j in range(len(y[0]))]
            for i in range(len(x))]


def observed(p):
    import scipy.linalg
    w, v = scipy.linalg.eigh(p["a"], p["b"], type=p["type"])
    w = w.tolist()
    v = v.tolist()
    a, b, t = p["a"], p["b"], p["type"]

    # Form the two sides of the equation requested through `type`.
    if t == 1:
        lhs = matmul(a, v)
        rhs = matmul(b, v)
    elif t == 2:
        lhs = matmul(a, matmul(b, v))
        rhs = v
    else:
        lhs = matmul(b, matmul(a, v))
        rhs = v

    residual = 0.0
    for i in range(len(lhs)):
        for j in range(len(lhs[0])):
            residual = max(residual, abs(lhs[i][j] - w[j] * rhs[i][j]))
    return float(residual)


def expected(p):
    # The eigh docstring specifies: "1 => a v = w b v",
    # "2 => a b v = w v", and "3 => b a v = w v".
    # Every returned eigenpair must satisfy its requested equation, so the
    # mathematically correct residual measured by observed() is exactly zero;
    # only floating-point rounding should separate the computed residual from it.
    return 0.0


def same(a, b):
    # Correct residuals are at rounding level; solving the wrong equation gives O(1) residuals.
    return abs(a - b) < 1e-8
