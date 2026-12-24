"""sympy.ask(Q.integer(Abs(arg)), ...) wrongly returns False for non-real non-integers."""


def cases():
    return [
        ("Abs(x) with ~Q.integer(x)", True, {"expr": "shift", "sign": 1, "shift": 0, "assump": "not_int"}),
        ("Abs(x) with Q.imaginary(x)", True, {"expr": "shift", "sign": 1, "shift": 0, "assump": "imag"}),
        ("Abs(x) with ~Q.real(x)", True, {"expr": "shift", "sign": 1, "shift": 0, "assump": "not_real"}),
        ("Abs(x) with Q.complex(x) & ~Q.integer(x)", True, {"expr": "shift", "sign": 1, "shift": 0, "assump": "complex_not_int"}),
        ("Abs(x + I*y) with integer x, nonzero integer y", True, {"expr": "lin2", "a": 1, "b": 1, "assump": "int_x_int_y_nz_y"}),
        ("Abs(3*x + 4*I*x) with nonzero integer x", True, {"expr": "lin1", "a": 3, "b": 4, "assump": "int_x_nz_x"}),
        ("Abs(x) with Q.integer(x)", False, {"expr": "shift", "sign": 1, "shift": 0, "assump": "int"}),
        ("Abs(x) with Q.real(x)", False, {"expr": "shift", "sign": 1, "shift": 0, "assump": "real"}),
        ("Abs(x) with Q.complex(x)", False, {"expr": "shift", "sign": 1, "shift": 0, "assump": "complex"}),
        ("Abs(x) with Q.positive(x)", False, {"expr": "shift", "sign": 1, "shift": 0, "assump": "pos"}),
        ("Abs(I*x) with Q.integer(x)", False, {"expr": "ix", "a": 1, "assump": "int"}),
        ("Abs(x/2) with Q.odd(x)", False, {"expr": "half", "shift": 0, "assump": "odd"}),
    ]


def _build(p):
    from sympy import Abs, I, Integer, Q, Symbol

    x, y = Symbol("x"), Symbol("y")
    e = p["expr"]
    if e == "shift":
        expr = Abs(Integer(p["sign"]) * x + Integer(p["shift"]))
    elif e == "lin2":
        expr = Abs(Integer(p["a"]) * x + Integer(p["b"]) * I * y)
    elif e == "lin1":
        expr = Abs(Integer(p["a"]) * x + Integer(p["b"]) * I * x)
    elif e == "ix":
        expr = Abs(Integer(p["a"]) * I * x)
    elif e == "half":
        expr = Abs(Integer(2 * p["shift"] + 1) * x / Integer(2))
    else:
        raise ValueError(e)

    amap = {
        "not_int": ~Q.integer(x),
        "imag": Q.imaginary(x),
        "not_real": ~Q.real(x),
        "complex_not_real": Q.complex(x) & ~Q.real(x),
        "complex_not_int": Q.complex(x) & ~Q.integer(x),
        "finite_not_int": Q.finite(x) & ~Q.integer(x),
        "not_rat": ~Q.rational(x),
        "int_x_int_y_nz_y": Q.integer(x) & Q.integer(y) & Q.nonzero(y),
        "int_x_nz_x": Q.integer(x) & Q.nonzero(x),
        "int": Q.integer(x),
        "real": Q.real(x),
        "complex": Q.complex(x),
        "pos": Q.positive(x),
        "nonint": Q.noninteger(x),
        "odd": Q.odd(x),
    }
    return expr, amap[p["assump"]]


def observed(p):
    from sympy import Q, ask

    expr, assump = _build(p)
    ans = ask(Q.integer(expr), assump)
    return None if ans is None else bool(ans)


def expected(p):
    # - When x is an integer, |+-x + shift| and |a*I*x| are always integers: True.
    # - When x is odd, |(2*shift+1)*x/2| is a half-integer, never an integer: False.
    # - Otherwise |arg| may or may not be an integer (e.g. x = 3 + 4*I gives |x| = 5,
    #   x = 3*I gives |x| = 3), or is undecided under SymPy's assumptions: None.
    e, a = p["expr"], p["assump"]
    if e in ("shift", "ix") and a == "int":
        return True
    if e == "half" and a == "odd":
        return False
    return None
