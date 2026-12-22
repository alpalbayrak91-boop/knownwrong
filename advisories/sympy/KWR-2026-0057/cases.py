"""sympy.Integral of Abs(sin(x)) over several periods returns 2 instead of the true area."""
import math


def cases():
    return [
        ("abs(sin) 0..7pi", True, {"func": "sin", "n": 7}),
        ("abs(sin) 0..3pi", True, {"func": "sin", "n": 3}),
        ("abs(cos) 0..4pi", True, {"func": "cos", "n": 4}),
        ("abs(sin) 0..pi (one half period)", False, {"func": "sin", "n": 1}),
        ("abs(sin) 0..2pi (one full period)", False, {"func": "sin", "n": 2}),
        ("abs(cos) 0..2pi (one full period)", False, {"func": "cos", "n": 2}),
    ]


def expected(p):
    # |sin(x)| and |cos(x)| each have area exactly 2 on every interval of length pi:
    # integral(sin(x), (x, 0, pi)) = [-cos(x)]_0^pi = 2, and |cos| is the same shape
    # shifted by pi/2. Over [0, n*pi] there are n such half-periods, so the area is 2*n.
    # (Near misses: n=1 gives 2, n=2 gives 4, matching the known values.)
    return 2.0 * p["n"]


def observed(p):
    import sympy
    x = sympy.symbols("x")
    f = sympy.sin(x) if p["func"] == "sin" else sympy.cos(x)
    # Exact limits 0 and n*pi so the integral is evaluated symbolically.
    return float(sympy.Integral(sympy.Abs(f), (x, 0, p["n"] * sympy.pi)).doit())
