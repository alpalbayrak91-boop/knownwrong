"""evalf() stores an exact zero as "no value". A negative power of it was returned as "no value" too, that is, as 0."""
import cmath
import math
from fractions import Fraction


def at(x, base="x", power=1, num="1", y=None, add=0, factor=1, outer="", call="Expr.evalf", digits=15, **more):
    return dict({"x": x, "y": y, "num": num, "base": base, "power": power, "add": add, "factor": factor, "outer": outer,
                 "call": call, "digits": digits, "chop": False, "real": False}, **more)


def cases():
    return [
        ("1/x", True, at(0)),
        ("1 + 1/x", True, at(0, add=1)),
        ("1/(3*x**2) at 0", True, at(0, "3*x**2")),
        ("y/(x**2 + y**2)**(3/2) at the origin", True, at(0, "x**2 + y**2", "3/2", "y", y=0)),
        ("cos(x)/sin(2*x)", True, at(0, "sin(2*x)", num="cos(x)")),
        ("exp(-1/x)", True, at(0, factor=-1, outer="exp")),
        ("N(2/x**2, 30, subs={x: 0})", True, at(0, power=2, factor=2, call="N", digits=30)),
        ("1/x at 2", False, at(2)),
        ("1 + 1/x at 1/2", False, at("1/2", add=1)),
        ("sin(x)/(x + 2) at 0: the denominator is not 0", False, at(0, "x + 2", num="sin(x)")),
        ("y/x at x = 0, y left as a symbol", False, at(0, num="y")),
    ]


def number(v):
    import sympy

    return sympy.Rational(v) if isinstance(v, str) else v


def build(p):
    """The expression and the values for its symbols."""
    import sympy

    x, y = (sympy.Symbol(s, real=p["real"] or None) for s in "xy")
    known = {"x": x, "y": y, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan}
    e = number(p["add"]) + number(p["factor"]) * eval(p["num"], known) * eval(p["base"], known) ** -number(p["power"])
    e = {"": sympy.sympify, "exp": sympy.exp, "Abs": sympy.Abs, "1/(1 + ...)": lambda e: 1 / (1 + e)}[p["outer"]](e)
    return e, dict([(x, number(p["x"]))] + ([] if p["y"] is None else [(y, number(p["y"]))]))


def plain(value):
    import sympy

    if value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo) or value.free_symbols:
        return "no finite value"
    return complex(value)


def observed(p):
    import sympy

    e, values = build(p)
    where, _, method = p["call"].rpartition(".")
    if where == "Matrix":
        return plain(getattr(sympy.Matrix([e, 1]), method)(p["digits"], subs=values, chop=p["chop"])[0])
    if where == "Expr":
        return plain(getattr(e, method)(p["digits"], subs=values, chop=p["chop"]))
    return plain(sympy.N(e, p["digits"], subs=values, chop=p["chop"]))


def expected(p):
    x_val = float(Fraction(p["x"]))
    trig = {"sin": math.sin, "cos": math.cos, "tan": math.tan}
    if "y" in (p["num"] + p["base"]) and p["y"] is None:
        if "y" in p["num"]:
            return "no finite value"
        top0 = eval(p["num"], {"x": x_val, **trig})
        b1 = eval(p["base"], {"x": x_val, "y": 1.0, **trig})
        b2 = eval(p["base"], {"x": x_val, "y": 2.0, **trig})
        if top0 == 0 and (b1 != 0 or b2 != 0):
            e = float(Fraction(p["add"]))
            if p["outer"] == "1/(1 + ...)" and abs(1 + e) < 1e-15:
                return "no finite value"
            return {"": complex, "exp": cmath.exp, "Abs": abs, "1/(1 + ...)": lambda e: 1 / (1 + e)}[p["outer"]](e)
        return "no finite value"
    names = {"x": x_val, "y": float(Fraction(p["y"] or 0)), **trig}
    top, bottom = eval(p["num"], names), eval(p["base"], names)
    if bottom == 0:
        # When x is real, SymPy simplifies (x**2)**(-3/2) to Abs(x)/x**4, which gives 0*zoo = nan at x = 0.
        real_abs_nan = (
            p.get("real")
            and Fraction(p["x"]) == 0
            and Fraction(p["power"]) == Fraction(3, 2)
            and p["base"] in ("x**2", "x**2*y")
        )
        if p["outer"] == "1/(1 + ...)" and top != 0 and not real_abs_nan:
            return 0j
        return "no finite value"
    e = float(Fraction(p["add"])) + float(Fraction(p["factor"])) * top * complex(bottom) ** -float(Fraction(p["power"]))
    if p["outer"] == "1/(1 + ...)" and abs(1 + e) < 1e-15:
        return "no finite value"
    return {"": complex, "exp": cmath.exp, "Abs": abs, "1/(1 + ...)": lambda e: 1 / (1 + e)}[p["outer"]](e)


def same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return cmath.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
