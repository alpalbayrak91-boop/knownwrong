"""sympy.ask returns wrong Q.real and Q.imaginary answers for products of real and imaginary factors that may vanish."""


def cases():
    return [
        ("Q.real(I*x), real x", True,
         {"pred": "real", "kind": "I*x", "c": 1, "x_assum": "real", "via": "symbol"}),
        ("Q.imaginary(I*x), real x via ask", True,
         {"pred": "imaginary", "kind": "I*x", "c": 1, "x_assum": "real", "via": "ask"}),
        ("Q.real(x*y), nonnegative x, imaginary y", True,
         {"pred": "real", "kind": "x*y", "c": 2, "x_assum": "nonnegative", "via": "ask"}),
        ("Q.real(I*x), zero x", True,
         {"pred": "real", "kind": "I*x", "c": 1, "x_assum": "zero", "via": "symbol"}),
        ("Q.imaginary(I*x), integer x", True,
         {"pred": "imaginary", "kind": "I*x", "c": -3, "x_assum": "integer", "via": "symbol"}),
        ("Q.real(0*I*x), real x (simplifies to 0)", False,
         {"pred": "real", "kind": "I*x", "c": 0, "x_assum": "real", "via": "symbol"}),
        ("Q.real(I*x), nonzero real x", False,
         {"pred": "real", "kind": "I*x", "c": 1, "x_assum": "nonzero_real", "via": "symbol"}),
        ("Q.imaginary(I*x), positive x", False,
         {"pred": "imaginary", "kind": "I*x", "c": 2, "x_assum": "positive", "via": "ask"}),
        ("Q.real(I*x), unconstrained x", False,
         {"pred": "real", "kind": "I*x", "c": 1, "x_assum": "none", "via": "symbol"}),
        ("Q.real(2*x), real x (no imaginary factor)", False,
         {"pred": "real", "kind": "c*x", "c": 2, "x_assum": "real", "via": "symbol"}),
    ]


def _build(p):
    from sympy import I, Q, S, Symbol

    xa = p["x_assum"]
    if p["via"] == "symbol":
        kw = {}
        if xa == "nonzero_real":
            kw = {"real": True, "nonzero": True}
        elif xa != "none":
            kw = {xa: True}
        x = Symbol("x", **kw)
        y = Symbol("y", imaginary=True)
        assum = S.true
    else:
        x = Symbol("x")
        y = Symbol("y")
        qmap = {
            "real": Q.real(x),
            "integer": Q.integer(x),
            "nonnegative": Q.nonnegative(x),
            "even": Q.even(x),
            "zero": Q.zero(x),
            "nonzero_real": Q.real(x) & Q.nonzero(x),
            "positive": Q.positive(x),
            "odd": Q.odd(x),
            "none": S.true,
        }
        assum = qmap[xa]
        if p["kind"] == "x*y":
            assum = assum & Q.imaginary(y)
    c = p["c"]
    if p["kind"] == "I*x":
        expr = c * I * x
    elif p["kind"] == "x*y":
        expr = c * x * y
    else:
        expr = c * x
    pred = getattr(Q, p["pred"])
    return pred, expr, assum


def observed(p):
    from sympy import ask

    pred, expr, assum = _build(p)
    return str(ask(pred(expr), assum))


def expected(p):
    xa = p["x_assum"]
    pred = p["pred"]
    if p["c"] == 0:
        return "True" if pred == "real" else "False"
    if p["kind"] == "c*x":
        if pred == "real":
            return "True" if xa != "none" else "None"
        return "False" if xa != "none" else "None"
    if xa == "zero":
        return "True" if pred == "real" else "False"
    if xa in ("nonzero_real", "positive", "odd"):
        return "True" if pred == "imaginary" else "False"
    return "None"
