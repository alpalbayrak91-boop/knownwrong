"""solveset returns EmptySet for rational identities whose combined numerator cancels to zero."""
from fractions import Fraction


def cases():
    return [
        ("complex identity, pole at 1", True,
         {"a": 1, "b": -1, "c": 1, "pole": 1, "func": "solveset",
          "use_eq": False, "domain": "Complexes", "probes": [0, 1, 2]}),
        ("real identity via solveset_real, pole at 1", True,
         {"a": 1, "b": -1, "c": 1, "pole": 1, "func": "solveset_real",
          "use_eq": False, "domain": "Reals", "probes": [0, 1, 2]}),
        ("Eq form identity, pole at 2", True,
         {"a": 1, "b": -2, "c": 1, "pole": 2, "func": "solveset_complex",
          "use_eq": True, "domain": "Complexes", "probes": [0, 2, 3]}),
        ("solvify identity, pole at 1", True,
         {"a": 1, "b": -1, "c": 1, "pole": 1, "func": "solvify",
          "use_eq": False, "domain": "Reals", "probes": [0, 1, 2]}),
        ("identity on Interval(-3, 3) with pole at 5 outside interval", True,
         {"a": 2, "b": -10, "c": 2, "pole": 5, "func": "solveset",
          "use_eq": False, "domain": "Interval", "probes": [4, 5, 6]}),
        ("complex non-identity, root 0", False,
         {"a": 2, "b": -1, "c": 1, "pole": 1, "func": "solveset",
          "use_eq": False, "domain": "Complexes", "probes": [0, 1, 2]}),
        ("real non-identity, only root is excluded pole", False,
         {"a": 1, "b": -1, "c": 2, "pole": 1, "func": "solveset_real",
          "use_eq": False, "domain": "Reals", "probes": [0, 1, 2]}),
        ("Eq non-identity, root 2", False,
         {"a": 2, "b": -3, "c": 1, "pole": 1, "func": "solveset",
          "use_eq": True, "domain": "Complexes", "probes": [0, 1, 2]}),
        ("degenerate zero numerator drops pole before solveset", False,
         {"a": 0, "b": 0, "c": 0, "pole": 3, "func": "solveset",
          "use_eq": False, "domain": "Reals", "probes": [0, 3]}),
    ]


def _make_expr_and_domain(p):
    import sympy as sp

    x = sp.Symbol("x")
    pole = sp.Integer(p["pole"])
    lhs = sp.Integer(p["a"]) * x / (x - pole) + sp.Integer(p["b"]) / (x - pole)
    rhs = sp.Integer(p["c"])
    expr = sp.Eq(lhs, rhs) if p.get("use_eq") else lhs - rhs
    dom_name = p["domain"]
    if dom_name == "Reals":
        domain = sp.S.Reals
    elif dom_name == "Integers":
        domain = sp.S.Integers
    elif dom_name == "Interval":
        domain = sp.Interval(-3, 3)
    else:
        domain = sp.S.Complexes
    return x, expr, domain


def _pole_cancelled_at_construction(p):
    return (p["a"] == 0 and p["b"] == 0) or (p["pole"] == 0 and p["b"] == 0)


def observed(p):
    import sympy as sp
    from sympy.solvers.solveset import solveset_complex, solveset_real, solvify

    x, expr, domain = _make_expr_and_domain(p)
    func = p.get("func", "solveset")
    if func == "solvify":
        res = solvify(expr, x, domain)
        return None if res is None else [q in res for q in p["probes"]]
    if func == "solveset_real":
        solutions = solveset_real(expr, x)
    elif func == "solveset_complex":
        solutions = solveset_complex(expr, x)
    else:
        solutions = sp.solveset(expr, x, domain=domain)
    return [not bool(solutions.is_empty)] + [bool(solutions.contains(sp.Integer(q))) for q in p["probes"]]


def expected(p):
    a, b, c, pole = p["a"], p["b"], p["c"], p["pole"]
    slope = a - c
    intercept = b + c * pole
    pole_gone = _pole_cancelled_at_construction(p)
    dom = p["domain"]
    if slope == 0 and intercept == 0:
        if p.get("func") == "solvify":
            return None
        roots = None
        non_empty = True
    elif pole_gone or slope == 0:
        roots = []
        non_empty = False
    else:
        r = Fraction(-intercept, slope)
        if not pole_gone and r == pole:
            roots = []
            non_empty = False
        elif dom == "Integers" and r.denominator != 1:
            roots = []
            non_empty = False
        elif dom == "Interval" and not (-3 <= r <= 3):
            roots = []
            non_empty = False
        else:
            roots = [r]
            non_empty = True

    in_interval = dom == "Interval"

    def is_solution(q):
        if in_interval and not (-3 <= q <= 3):
            return False
        if not pole_gone and q == pole:
            return False
        if roots is None:
            return True
        return Fraction(q) in roots

    if p.get("func") == "solvify":
        return [is_solution(q) for q in p["probes"]]
    return [non_empty] + [is_solution(q) for q in p["probes"]]
