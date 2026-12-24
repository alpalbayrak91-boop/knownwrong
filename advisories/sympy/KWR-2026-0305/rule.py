import random


def sample(rng: random.Random):
    pole = rng.choice([-3, -2, -1, 1, 2, 3])
    func = rng.choice(["solveset", "solveset", "solveset_real", "solveset_complex"])
    if func == "solveset_real":
        domain = "Reals"
    elif func == "solveset_complex":
        domain = "Complexes"
    else:
        domain = rng.choice(["Complexes", "Reals", "Integers", "Interval"])

    use_eq = rng.choice([False, True])
    if rng.random() < 0.45:
        a = rng.choice([-2, -1, 1, 2, 3])
        c = a
        b = -c * pole
    else:
        a = rng.choice([-2, -1, 1, 2, 3])
        c = rng.choice([-2, -1, 1, 2, 3])
        b = rng.randint(-4, 4)
        if a == c and b == -c * pole:
            b += 1

    probes = sorted({pole - 1, pole, pole + 1, 0})
    return {
        "a": a,
        "b": b,
        "c": c,
        "pole": pole,
        "func": func,
        "use_eq": use_eq,
        "domain": domain,
        "probes": probes,
    }


def applies(p):
    return p["a"] == p["c"] and p["b"] == -p["c"] * p["pole"]


def workaround(p):
    import sympy as sp
    from sympy.solvers.solvers import denoms

    x = sp.Symbol("x")
    pole = sp.Integer(p["pole"])
    lhs = sp.Integer(p["a"]) * x / (x - pole) + sp.Integer(p["b"]) / (x - pole)
    rhs = sp.Integer(p["c"])
    expr = lhs - rhs
    dom_name = p["domain"]
    domain = {
        "Reals": sp.S.Reals,
        "Integers": sp.S.Integers,
        "Interval": sp.Interval(-3, 3),
    }.get(dom_name, sp.S.Complexes)

    g, _ = sp.fraction(sp.together(expr))
    if g.is_zero:
        excluded = sp.Union(*[sp.solveset(d, x, domain) for d in denoms(expr, x)])
        solutions = domain - excluded
    else:
        solutions = sp.solveset(expr, x, domain=domain)
    return [bool(solutions.contains(sp.Integer(q))) for q in p["probes"]]
