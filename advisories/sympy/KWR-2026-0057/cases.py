"""Symbolic definite integration of Abs(sin(k*x)) or Abs(cos(k*x)) treats the trig function as negative outside [0, 2*pi/k)."""
import math


def cases():
    return [
        ("Integral Abs(sin) 0..7pi", True,
         {"api": "Integral", "func": "sin", "k": 1, "a_num": 0, "b_num": 14, "den": 2}),
        ("integrate Abs(cos) -pi/2..pi/2", True,
         {"api": "integrate", "func": "cos", "k": 1, "a_num": -1, "b_num": 1, "den": 2}),
        ("integrate Abs(sin(2x)) 0..2pi", True,
         {"api": "integrate", "func": "sin", "k": 2, "a_num": 0, "b_num": 4, "den": 2}),
        ("integrate Abs(sin) -2pi..0", True,
         {"api": "integrate", "func": "sin", "k": 1, "a_num": -4, "b_num": 0, "den": 2}),
        ("Integral Abs(sin) 0..2pi (inside first period)", False,
         {"api": "Integral", "func": "sin", "k": 1, "a_num": 0, "b_num": 4, "den": 2}),
        ("integrate Abs(sin) -pi..pi (sin<=0 on -pi..0)", False,
         {"api": "integrate", "func": "sin", "k": 1, "a_num": -2, "b_num": 2, "den": 2}),
        ("integrate Abs(cos) pi/2..3pi/2", False,
         {"api": "integrate", "func": "cos", "k": 1, "a_num": 1, "b_num": 3, "den": 2}),
    ]


def _antideriv_abs_sin(u):
    # Exact antiderivative of |sin(u)| on R: 2*floor(u/pi) + (1 - cos(u - pi*floor(u/pi)))
    m = math.floor(u / math.pi)
    r = u - m * math.pi
    return 2.0 * m + (1.0 - math.cos(r))


def expected(p):
    # Integral of |sin(k*x)| or |cos(k*x)| over [a, b] where a = (a_num/den)*pi, b = (b_num/den)*pi.
    k = p["k"]
    a = p["a_num"] * math.pi / p["den"]
    b = p["b_num"] * math.pi / p["den"]
    shift = 0.0 if p["func"] == "sin" else math.pi / 2.0
    return (_antideriv_abs_sin(k * b + shift) - _antideriv_abs_sin(k * a + shift)) / k


def observed(p):
    import sympy

    x = sympy.symbols("x")
    k = p["k"]
    f = sympy.sin(k * x) if p["func"] == "sin" else sympy.cos(k * x)
    a = sympy.Rational(p["a_num"], p["den"]) * sympy.pi
    b = sympy.Rational(p["b_num"], p["den"]) * sympy.pi
    if p["api"] == "Integral":
        res = sympy.Integral(sympy.Abs(f), (x, a, b)).doit()
    else:
        res = sympy.integrate(sympy.Abs(f), (x, a, b))
    return float(res.evalf())
