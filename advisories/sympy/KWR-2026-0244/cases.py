"""rsolve and rsolve_hyper return non-solutions when polynomial forcing degree >= 1 and 1 is not a characteristic root."""


def cases():
    return [
        ("original issue, f(n+1) - 2*f(n) = 1 - n (deg 1)", True,
         {"fn": "rsolve", "c": [-2, 1], "rhs": [1, -1], "init": None}),
        ("quadratic forcing, f(n+1) - 3*f(n) = n**2 (deg 2)", True,
         {"fn": "rsolve", "c": [-3, 1], "rhs": [0, 0, 1], "init": None}),
        ("with initial condition f(0) = 1", True,
         {"fn": "rsolve", "c": [-2, 1], "rhs": [1, -1], "init": [1]}),
        ("second-order recurrence, rsolve_hyper (deg 1)", True,
         {"fn": "rsolve_hyper", "c": [6, -5, 1], "rhs": [1, -1], "init": None}),
        ("non-monic recurrence 2*f(n+1) - 3*f(n) = 1 - n", True,
         {"fn": "rsolve", "c": [-3, 2], "rhs": [1, -1], "init": None}),
        ("constant forcing (deg 0)", False,
         {"fn": "rsolve", "c": [-2, 1], "rhs": [3], "init": None}),
        ("eigen-polynomial forcing f(n+2) - 2*f(n+1) - 3*f(n) = n - 1", False,
         {"fn": "rsolve", "c": [-3, -2, 1], "rhs": [-1, 1], "init": None}),
        ("characteristic root at 1 with linear forcing f(n+1) - f(n) = n", False,
         {"fn": "rsolve", "c": [-1, 1], "rhs": [0, 1], "init": None}),
    ]


def _check_solution(sp, sol, c, rhs, n, init):
    if sol is None:
        return ["None"]
    sol_eval = sol.subs({s: 1 for s in sol.free_symbols if s != n})
    residuals = []
    for k in range(4):
        res = sum(c[i] * sol_eval.subs(n, k + i) for i in range(len(c)))
        rhs_k = sum(rhs[i] * (k ** i) for i in range(len(rhs)))
        residuals.append(str(sp.expand(res - rhs_k)))
    if init is not None:
        for k, val in enumerate(init):
            residuals.append(str(sp.expand(sol_eval.subs(n, k) - val)))
    return residuals


def observed(p):
    import sympy as sp
    n = sp.Symbol("n")
    f = sp.Function("f")
    c, rhs = p["c"], p["rhs"]
    rhs_expr = sum(rhs[i] * (n ** i) for i in range(len(rhs)))
    if p["fn"] == "rsolve_hyper":
        sol = sp.rsolve_hyper(c, rhs_expr, n, symbols=False)
    else:
        eq = sp.Eq(sum(c[i] * f(n + i) for i in range(len(c))), rhs_expr)
        init_dict = {f(k): v for k, v in enumerate(p["init"])} if p["init"] is not None else None
        sol = sp.rsolve(eq, f(n), init_dict)
    return _check_solution(sp, sol, c, rhs, n, p["init"])


def expected(p):
    count = 4 + (len(p["init"]) if p["init"] is not None else 0)
    return ["0"] * count
