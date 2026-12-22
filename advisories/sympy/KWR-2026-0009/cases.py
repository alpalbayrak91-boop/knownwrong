"""sympy.ask(Q.integer(...)) wrongly reports unrestricted integer-symbol quotients as integers."""
from fractions import Fraction


def cases():
    return [
        ("x/y with only integer assumptions", True, {"expr": "x/y", "fixed": {}}),
        ("1/x with only integer assumptions", True, {"expr": "1/x", "fixed": {}}),
        ("2/x with only integer assumptions", True, {"expr": "2/x", "fixed": {}}),
        ("x/y with denominator fixed to 1", False, {"expr": "x/y", "fixed": {"y": 1}}),
        ("1/x with x fixed to -1", False, {"expr": "1/x", "fixed": {"x": -1}}),
        ("product rather than quotient", False, {"expr": "x*y", "fixed": {}}),
        ("sum rather than quotient", False, {"expr": "x + y", "fixed": {}}),
        ("square rather than reciprocal", False, {"expr": "x**2", "fixed": {}}),
    ]


def expected(p):
    # True is sound only if every valid integer assignment gives an integer.
    # Exact evaluation finds both kinds of assignment for each unrestricted
    # quotient: for example, x/y is 2 at (2, 1) and 1/2 at (1, 2), so ask must
    # return None. The other expressions are integer polynomials or have their
    # denominator fixed to 1 or -1, so integer closure makes True sound.
    saw_integer = False
    saw_fraction = False
    for x in range(-4, 5):
        for y in range(-4, 5):
            values = {"x": x, "y": y}
            if any(values[name] != value for name, value in p["fixed"].items()):
                continue
            try:
                value = eval(
                    p["expr"],
                    {"__builtins__": {}},
                    {name: Fraction(number) for name, number in values.items()},
                )
            except ZeroDivisionError:
                continue
            if value.denominator == 1:
                saw_integer = True
            else:
                saw_fraction = True
    assert saw_integer
    return None if saw_fraction else True


def observed(p):
    from sympy import Symbol, ask, Q
    syms = {name: Symbol(name, integer=True) for name in ("x", "y")}
    expr = eval(p["expr"], {"__builtins__": {}}, syms)
    for name, value in p["fixed"].items():
        expr = expr.subs(syms[name], value)
    assumption = Q.integer(syms["x"]) & Q.integer(syms["y"])
    answer = ask(Q.integer(expr), assumption)
    return None if answer is None else bool(answer)
