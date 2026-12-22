"""rsolve can return an expression that does not satisfy its recurrence."""


def cases():
    # c = [-2, 1] means f(n+1) - 2*f(n); rhs lists polynomial coefficients
    # in ascending order, so [1, -1] is the original issue's 1 - n.
    return [
        ("original issue, a = 1", True,
         {"c": [-2, 1], "rhs": [1, -1]}),
        ("scaled forcing, a = 2", True,
         {"c": [-2, 1], "rhs": [2, -2]}),
        ("negated forcing, a = -1", True,
         {"c": [-2, 1], "rhs": [-1, 1]}),
        ("constant forcing", False,
         {"c": [-2, 1], "rhs": [1]}),
        ("homogeneous recurrence", False,
         {"c": [-2, 1], "rhs": [0]}),
        ("nonconstant forcing with unit characteristic root", False,
         {"c": [-1, 1], "rhs": [0, 1]}),
    ]


def observed(p):
    import sympy as sp

    n = sp.Symbol("n")
    f = sp.Function("f")
    c, rhs = p["c"], p["rhs"]
    equation = sp.Eq(
        sum(c[i] * f(n + i) for i in range(len(c))),
        sum(rhs[i] * n**i for i in range(len(rhs))),
    )
    solution = sp.rsolve(equation, f(n))

    # Select one member of the claimed general solution.  A correct general
    # solution must satisfy the recurrence for this choice of constants too.
    solution = solution.subs(
        {symbol: 1 for symbol in solution.free_symbols if symbol != n}
    )

    residuals = []
    for k in range(4):
        residual = sum(
            c[i] * solution.subs(n, k + i) for i in range(len(c))
        )
        residual -= sum(rhs[i] * k**i for i in range(len(rhs)))
        residuals.append(str(sp.simplify(residual)))
    return residuals


def expected(p):
    # observed() reports c0*y(k) + c1*y(k+1) - rhs(k).  By the defining
    # equation of a recurrence solution, exact back-substitution must give
    # zero at every test point, regardless of the arbitrary constant's value.
    return ["0" for _ in range(4)]
