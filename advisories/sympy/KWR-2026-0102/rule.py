"""Condition and workaround for KWR-2026-0102."""

_NONREAL_NONINT = {
    "not_int",
    "imag",
    "not_real",
    "complex_not_real",
    "complex_not_int",
    "finite_not_int",
    "not_rat",
}

_X_INT = {"int", "int_x_nz_x", "int_x_int_y_nz_y", "odd"}


def sample(rng):
    branch = rng.choice(["shift", "shift", "lin2", "lin1", "safe"])
    if branch == "shift":
        sign = rng.choice([1, -1])
        shift = rng.randint(-6, 6)
        assump = rng.choice([
            "not_int",
            "imag",
            "not_real",
            "complex_not_real",
            "complex_not_int",
            "finite_not_int",
            "not_rat",
            "int",
            "int_x_nz_x",
            "real",
            "complex",
            "pos",
            "nonint",
        ])
        return {"expr": "shift", "sign": sign, "shift": shift, "assump": assump}
    if branch == "lin2":
        a = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        b = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        assump = rng.choice(["int_x_int_y_nz_y", "not_rat", "imag"])
        return {"expr": "lin2", "a": a, "b": b, "assump": assump}
    if branch == "lin1":
        a = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4, 5])
        b = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4, 12])
        assump = rng.choice(["int_x_nz_x", "int", "odd", "not_rat"])
        return {"expr": "lin1", "a": a, "b": b, "assump": assump}
    if rng.random() < 0.6:
        a = rng.choice([-5, -3, -2, -1, 0, 1, 2, 3, 5])
        return {"expr": "ix", "a": a, "assump": rng.choice(["int", "real", "complex", "not_rat", "imag"])}
    return {"expr": "half", "shift": rng.randint(-5, 5), "assump": "odd"}


def applies(p):
    e, a = p["expr"], p["assump"]
    if e == "shift" and a in _NONREAL_NONINT:
        return True
    if e == "ix" and abs(p["a"]) == 1 and a in _NONREAL_NONINT:
        return True
    if e == "lin2":
        if p["a"] != 0 and p["b"] != 0 and a == "int_x_int_y_nz_y":
            return True
        if p["b"] == 0 and abs(p["a"]) == 1 and a in _NONREAL_NONINT:
            return True
    if e == "lin1":
        if p["a"] != 0 and p["b"] != 0 and a in _X_INT:
            return True
        if (p["a"] == 0 and abs(p["b"]) == 1) or (p["b"] == 0 and abs(p["a"]) == 1):
            if a in _NONREAL_NONINT:
                return True
    return False


def workaround(p):
    from sympy import Abs, I, Integer, Q, Symbol, ask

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
    else:
        expr = Abs(Integer(2 * p["shift"] + 1) * x / Integer(2))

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
    assump = amap[p["assump"]]
    ans = ask(Q.integer(expr), assump)
    if ans is False and isinstance(expr, Abs) and ask(Q.real(expr.args[0]), assump) is not True:
        return None
    return None if ans is None else bool(ans)
