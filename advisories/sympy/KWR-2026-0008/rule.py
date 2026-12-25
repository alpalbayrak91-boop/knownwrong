import random


def sample(rng: random.Random):
    pred = rng.choice(["real", "imaginary"])
    kind = rng.choice(["I*x", "x*y", "c*x"])
    c = rng.choice([-3, -2, -1, 0, 1, 2, 3, 5])
    x_assum = rng.choice(["real", "integer", "nonnegative", "even", "zero", "nonzero_real", "positive", "odd", "none"])
    via = rng.choice(["symbol", "ask"])
    return {"pred": pred, "kind": kind, "c": c, "x_assum": x_assum, "via": via}


def applies(p):
    return p["c"] != 0 and p["kind"] != "c*x" and p["x_assum"] in ("real", "integer", "nonnegative", "even", "zero")


def workaround(p):
    from sympy import I, Q, S, Symbol, ask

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
    z_states = [ask(Q.zero(f), assum) for f in expr.as_ordered_factors()]
    if any(s is True for s in z_states):
        return str(ask(pred(S.Zero), assum))
    res = ask(pred(expr), assum)
    if any(s is None for s in z_states):
        if (p["pred"] == "real" and res is False) or (p["pred"] == "imaginary" and res is True):
            return "None"
    return str(res)
