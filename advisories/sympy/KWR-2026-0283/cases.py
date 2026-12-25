"""sympy.gcd and Poly.gcd lose shared factor x - r when heuristic GCD hits x = 2*r."""
import math
from fractions import Fraction


def polynomial_pair(c, r, a, b, shared, meth="gcd"):
    """Return low-degree-first coefficients of c*(x-r) and c*(x-r)*(a*x+b) or c*(a*x+b)."""
    pa = [-c * r, c]
    if shared:
        pb = [-c * b * r, c * (b - a * r), c * a]
    else:
        pb = [c * b, c * a]
    return {"a": pa, "b": pb, "c": c, "r": r, "fa": a, "fb": b, "shared": shared, "meth": meth}


def cases():
    return [
        ("issue example with content -32425", True, polynomial_pair(-32425, 35541, 2, 1, True)),
        ("primitive polynomials at threshold r=4851", True, polynomial_pair(1, 4851, 2, 1, True)),
        ("negative factor coefficients a=-3, b=-2 at r=4901", True, polynomial_pair(1, 4901, -3, -2, True)),
        ("Poly.gcd with a=3, b=2, r=10000", True, polynomial_pair(1, 10000, 3, 2, True, "poly_gcd")),
        ("a=4, b=3, r=5000", True, polynomial_pair(7, 5000, 4, 3, True)),
        ("below threshold r=4850", False, polynomial_pair(1, 4850, 2, 1, True)),
        ("island r=4900 where 99*isqrt(2*r+29) > 2*r", False, polynomial_pair(1, 4900, 2, 1, True)),
        ("negative root r=-35541", False, polynomial_pair(1, -35541, 2, 1, True)),
        ("opposite-sign factor a=-2, b=1", False, polynomial_pair(1, 10000, -2, 1, True)),
        ("b >= a (b=3, a=2)", False, polynomial_pair(1, 10000, 2, 3, True)),
        ("coprime large polynomials", False, polynomial_pair(1, 35541, 2, 1, False)),
    ]


def observed(p):
    from sympy import Poly, Symbol, gcd

    x = Symbol("x")
    a = sum(v * x ** i for i, v in enumerate(p["a"]))
    b = sum(v * x ** i for i, v in enumerate(p["b"]))
    if p.get("meth", "gcd") == "poly_gcd":
        result = Poly(a, x, domain="ZZ").gcd(Poly(b, x, domain="ZZ"))
    else:
        result = Poly(gcd(a, b), x, domain="ZZ")
    return [int(v) for v in reversed(result.all_coeffs())]


def expected(p):
    def content(coeffs):
        res = 0
        for v in coeffs:
            res = math.gcd(res, abs(v))
        return res

    a, b = p["a"], p["b"]
    ca, cb = content(a), content(b)
    common_content = math.gcd(ca, cb)
    pa = [v // ca for v in a]
    pb = [v // cb for v in b]

    root = Fraction(-pa[0], pa[1])
    at_root = sum(Fraction(v) * root ** i for i, v in enumerate(pb))
    if at_root != 0:
        return [common_content]

    sign = 1 if pa[-1] > 0 else -1
    return [sign * common_content * v for v in pa]
