"""sympy.gcd loses the shared factor x - 35541 in large-coefficient GCDs."""
import math
from fractions import Fraction


def polynomial_pair(c, r, shared):
    """Return low-degree-first coefficients of c*(x-r) and a second polynomial."""
    a = [-c * r, c]
    if shared:
        # c*(x-r)*(2*x+1) = c*(-r + (1-2*r)*x + 2*x**2)
        b = [-c * r, c * (1 - 2 * r), 2 * c]
    else:
        b = [c, 2 * c]  # c*(2*x+1), which is coprime to x-r
    return {"a": a, "b": b}


def cases():
    return [
        ("issue example with content -32425", True,
         polynomial_pair(-32425, 35541, True)),
        ("same primitive polynomials", True,
         polynomial_pair(1, 35541, True)),
        ("same polynomials with content +32425", True,
         polynomial_pair(32425, 35541, True)),
        ("same construction with a small root", False,
         polynomial_pair(1, 7, True)),
        ("small root but large content", False,
         polynomial_pair(32425, 7, True)),
        ("large coefficients but no shared factor", False,
         polynomial_pair(1, 35541, False)),
    ]


def observed(p):
    from sympy import Poly, Symbol, gcd
    x = Symbol("x")
    a = sum(v * x ** i for i, v in enumerate(p["a"]))
    b = sum(v * x ** i for i, v in enumerate(p["b"]))
    result = Poly(gcd(a, b), x, domain="ZZ")
    # Compare low-degree-first integer coefficients, including the constant case.
    return [int(v) for v in reversed(result.all_coeffs())]


def expected(p):
    # Rule used: gcd(f,g) is the gcd of their positive integer contents times
    # the gcd of their primitive parts, normalized to positive leading coefficient.
    def content(coeffs):
        result = 0
        for v in coeffs:
            result = math.gcd(result, abs(v))
        return result

    a, b = p["a"], p["b"]
    ca, cb = content(a), content(b)
    common_content = math.gcd(ca, cb)
    pa = [v // ca for v in a]
    pb = [v // cb for v in b]

    # Every a here is linear. After removing content, its factor divides b
    # exactly when b vanishes at a's rational root; Fraction makes this exact.
    root = Fraction(-pa[0], pa[1])
    at_root = sum(Fraction(v) * root ** i for i, v in enumerate(pb))
    if at_root != 0:
        return [common_content]

    sign = 1 if pa[-1] > 0 else -1
    return [sign * common_content * v for v in pa]
