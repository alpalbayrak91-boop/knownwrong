"""sympy.solve invents parameter-dependent roots for certain rational equations."""
import math
from fractions import Fraction


def cases():
    return [
        ("double root 2 over 4*a**2", True,
         {"num": [1, -4, 4], "den": "4*a**2"}),
        ("double root 2 over 2*a**2", True,
         {"num": [1, -4, 4], "den": "2*a**2"}),
        ("double root 1/2 over 4*a**2", True,
         {"num": [4, -4, 1], "den": "4*a**2"}),
        ("two distinct roots over a**2", False,
         {"num": [1, -3, 2], "den": "a**2"}),
        ("double root over a numeric denominator", False,
         {"num": [1, -4, 4], "den": "4"}),
        ("perfect square over a rather than a**2", False,
         {"num": [9, -6, 1], "den": "a"}),
    ]


def observed(p):
    import sympy
    x, a = sympy.symbols("x a")
    c2, c1, c0 = p["num"]
    numerator = c2*x**2 + c1*x + c0
    denominator = sympy.sympify(p["den"], locals={"a": a})
    solutions = sympy.solve(sympy.Eq(0, numerator/denominator), x)
    return sorted(str(solution) for solution in solutions)


def expected(p):
    # For every parameter value for which the denominator is nonzero, N/D = 0
    # exactly when N = 0. Thus the generic solution set is the root set of the
    # quadratic numerator and cannot depend on the denominator's parameter a.
    c2, c1, c0 = p["num"]
    discriminant = c1*c1 - 4*c2*c0
    if discriminant == 0:
        roots = [Fraction(-c1, 2*c2)]
    else:
        # Every nonzero discriminant in these cases is a perfect square, so the
        # quadratic formula requires only integer and rational arithmetic.
        root_discriminant = math.isqrt(discriminant)
        roots = [
            Fraction(-c1 - root_discriminant, 2*c2),
            Fraction(-c1 + root_discriminant, 2*c2),
        ]

    # Use exact rational notation rather than lossy floating-point strings.
    def format_root(root):
        if root.denominator == 1:
            return str(root.numerator)
        return "%d/%d" % (root.numerator, root.denominator)

    return sorted(format_root(root) for root in roots)
