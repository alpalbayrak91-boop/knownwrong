"""The expanded denominator makes sympy.residue drop the reported complex-pole residues."""
import cmath
import math


def cases():
    original = {"a": 1, "b": -3, "c": 3, "scale": 1, "form": "expanded"}
    return [
        ("expanded denominator, lower root", True,
         dict(original, root="lower")),
        ("expanded denominator, upper root", True,
         dict(original, root="upper")),
        ("expanded denominator, doubled numerator", True,
         dict(original, root="lower", scale=2)),
        # The issue report explicitly shows that this equivalent form works.
        ("same pole, denominator left unexpanded", False,
         dict(original, root="lower", form="factored")),
        # These complex poles do not trigger the expanded-denominator failure.
        ("complex pole of x**2 + 1", False,
         {"a": 1, "b": 0, "c": 1, "root": "lower", "scale": 1,
          "form": "expanded"}),
        ("Gaussian integer pole of x**2 + 2*x + 5", False,
         {"a": 1, "b": 2, "c": 5, "root": "upper", "scale": 1,
          "form": "expanded"}),
    ]


def observed(p):
    import sympy as sp
    x = sp.Symbol("x")
    a, b, c = p["a"], p["b"], p["c"]
    disc = sp.sqrt(b ** 2 - 4 * a * c)
    roots = {"lower": (-b - disc) / (2 * a),
             "upper": (-b + disc) / (2 * a)}
    root = roots[p["root"]]
    if p["form"] == "factored":
        denominator = (x - 1) * (x - 2) + 1
    else:
        denominator = a * x ** 2 + b * x + c
    f = p["scale"] * sp.cot(sp.pi * x) / denominator
    return complex(sp.N(sp.residue(f, x, root), 30))


def expected(p):
    # At a simple pole r of s*cot(pi*x)/Q(x), where cot is analytic,
    # the simple-pole residue rule gives s*cot(pi*r)/Q'(r).
    # Here Q'(r) = 2*a*r + b; all selected poles are non-real, so cot
    # is analytic there. cmath handles the complex roots and arguments.
    a, b, c = p["a"], p["b"], p["c"]
    disc = cmath.sqrt(b * b - 4 * a * c)
    roots = {"lower": (-b - disc) / (2 * a),
             "upper": (-b + disc) / (2 * a)}
    r = roots[p["root"]]
    z = math.pi * r
    cot_z = cmath.cos(z) / cmath.sin(z)
    return p["scale"] * cot_z / (2 * a * r + b)


def same(a, b):
    # Numerical evaluation can leave roundoff-sized imaginary components.
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
