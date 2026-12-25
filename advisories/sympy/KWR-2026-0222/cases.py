"""sympy.residue returns 0 at simple irrational or complex poles of expanded quadratics."""
import cmath


def cases():
    return [
        ("original issue denominator x**2 - 3*x + 3 (a=1, odd b)", True,
         {"a": 1, "b": -3, "c": 3, "sign": -1}),
        ("real irrational pole, x**2 - 3*x - 3", True,
         {"a": 1, "b": -3, "c": -3, "sign": -1}),
        ("a != 1 with even b, 2*x**2 + 4*x - 2", True,
         {"a": 2, "b": 4, "c": -2, "sign": 1}),
        ("a == 1, even b, common factor in pole numerator, x**2 - 4*x - 4", True,
         {"a": 1, "b": -4, "c": -4, "sign": -1}),
        ("non-primitive multiple 2*(x**2 - 4*x + 2)", True,
         {"a": 2, "b": -8, "c": 4, "sign": 1}),
        ("rational pole, 3*x**2 - 2*x - 1", False,
         {"a": 3, "b": -2, "c": -1, "sign": -1}),
        ("pure imaginary pole (b == 0), 2*x**2 + 4", False,
         {"a": 2, "b": 0, "c": 4, "sign": -1}),
        ("a == 1, even b, coprime pole numerator with non-squarefree disc/4, x**2 + 6*x + 1", False,
         {"a": 1, "b": 6, "c": 1, "sign": -1}),
        ("negative unit a == -1, -x**2 + 4*x - 2", False,
         {"a": -1, "b": 4, "c": -2, "sign": 1}),
        ("square leading coefficient a == 4, 4*x**2 + 8*x + 2", False,
         {"a": 4, "b": 8, "c": 2, "sign": -1}),
    ]


def _fmt(z):
    re = round(z.real, 8)
    im = round(z.imag, 8)
    return [0.0 if re == 0.0 else re, 0.0 if im == 0.0 else im]


def observed(p):
    import sympy as sp
    x = sp.Symbol("x")
    a, b, c, sign = p["a"], p["b"], p["c"], p["sign"]
    disc = b * b - 4 * a * c
    poly = a * x**2 + b * x + c
    r = (-b + sign * sp.sqrt(disc)) / (2 * a)
    val = complex(sp.residue(1 / poly, x, r).evalf())
    return _fmt(val)


def expected(p):
    a, b, c, sign = p["a"], p["b"], p["c"], p["sign"]
    disc = b * b - 4 * a * c
    val = 1.0 / (sign * cmath.sqrt(disc))
    return _fmt(val)
