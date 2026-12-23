"""solveset returns EmptySet for rational identities with removable poles.

For example, x/(x - 1) - 1/(x - 1) - 1 is zero wherever it is defined,
so its complex solutions are all complex numbers except x = 1.  The affected
release instead reports that there are no solutions.  Solution sets are
compared through their membership at informative points, including the pole.
"""
from fractions import Fraction


def cases():
    return [
        ("complex identity, pole at 1", True,
         {"a": 1, "b": -1, "c": 1, "pole": 1,
          "domain": "Complexes", "probes": [0, 1, 2]}),
        ("real identity, pole at 1", True,
         {"a": 1, "b": -1, "c": 1, "pole": 1,
          "domain": "Reals", "probes": [0, 1, 2]}),
        ("complex identity, pole at 2", True,
         {"a": 1, "b": -2, "c": 1, "pole": 2,
          "domain": "Complexes", "probes": [0, 2, 3]}),
        # Near misses: the combined numerator is not identically zero.
        ("complex non-identity, root 0", False,
         {"a": 2, "b": -1, "c": 1, "pole": 1,
          "domain": "Complexes", "probes": [0, 1, 2]}),
        ("real non-identity, only root is the excluded pole", False,
         {"a": 1, "b": -1, "c": 2, "pole": 1,
          "domain": "Reals", "probes": [0, 1, 2]}),
        ("complex non-identity, root 2", False,
         {"a": 2, "b": -3, "c": 1, "pole": 1,
          "domain": "Complexes", "probes": [0, 1, 2]}),
    ]


def observed(p):
    import sympy as sp
    x = sp.Symbol("x")
    pole = sp.Integer(p["pole"])
    # Keep the fractions as separate terms, as in the reported equation.
    expr = (sp.Integer(p["a"]) * x / (x - pole)
            + sp.Integer(p["b"]) / (x - pole)
            - sp.Integer(p["c"]))
    domain = sp.S.Reals if p["domain"] == "Reals" else sp.S.Complexes
    solutions = sp.solveset(expr, x, domain=domain)
    return [bool(solutions.contains(sp.Integer(q))) for q in p["probes"]]


def expected(p):
    # Over the common denominator x - pole, the expression has numerator
    #     n(x) = (a - c)*x + b + c*pole.
    # A rational expression is zero where its numerator is zero and its
    # denominator is nonzero.  If n is identically zero, every point except
    # the pole is therefore a solution; otherwise retain n's root unless it
    # coincides with the pole.
    a, b, c, pole = p["a"], p["b"], p["c"], p["pole"]
    slope = a - c
    intercept = b + c * pole
    if slope == 0 and intercept == 0:
        roots = None                 # identically zero: the whole domain
    elif slope == 0:
        roots = []                   # nonzero constant: no roots
    else:
        roots = [Fraction(-intercept, slope)]

    def is_solution(q):
        if q == pole:
            return False             # the original expression is undefined
        if roots is None:
            return True
        return Fraction(q) in roots

    return [is_solution(q) for q in p["probes"]]
