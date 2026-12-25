import random


def sample(rng: random.Random):
    pole = rng.choice([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5])
    func = rng.choice(["solveset", "solveset", "solveset_real", "solveset_complex", "solvify"])
    if func == "solveset_real":
        domain = "Reals"
    elif func == "solveset_complex":
        domain = "Complexes"
    else:
        domain = rng.choice(["Complexes", "Reals", "Integers", "Interval"])

    use_eq = rng.choice([False, True])
    mode = rng.random()
    if mode < 0.40:
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        c = a
        b = -c * pole
    elif mode < 0.50:
        a = 0
        b = 0
        c = 0
    else:
        a = rng.randint(-5, 5)
        c = rng.randint(-5, 5)
        b = rng.randint(-15, 15)
        if a == c and b == -c * pole:
            b += 1

    if domain == "Interval":
        probes = sorted({-2, 0, 2, pole})
    else:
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
    a, b, c, pole = p["a"], p["b"], p["c"], p["pole"]
    if not (a == c and b == -c * pole):
        return False
    if (a == 0 and b == 0) or (pole == 0 and b == 0):
        return False
    return True


def workaround(p):
    import sympy as sp
    from sympy.solvers.solvers import denoms
    from sympy.solvers.solveset import solvify

    x = sp.Symbol("x")
    pole = sp.Integer(p["pole"])
    lhs = sp.Integer(p["a"]) * x / (x - pole) + sp.Integer(p["b"]) / (x - pole)
    rhs = sp.Integer(p["c"])
    expr = sp.Eq(lhs, rhs) if p.get("use_eq") else lhs - rhs
    dom_name = p["domain"]
    domain = {
        "Reals": sp.S.Reals,
        "Integers": sp.S.Integers,
        "Interval": sp.Interval(-3, 3),
    }.get(dom_name, sp.S.Complexes)

    func = p.get("func", "solveset")
    diff = expr.lhs - expr.rhs if isinstance(expr, sp.Equality) else expr
    g, _ = sp.fraction(sp.together(diff))
    if g.is_zero:
        if func == "solvify":
            return None
        excluded = sp.Union(*[sp.solveset(d, x, domain) for d in denoms(diff, x)])
        solutions = domain - excluded
    elif func == "solvify":
        res = solvify(expr, x, domain)
        return None if res is None else [q in res for q in p["probes"]]
    else:
        solutions = sp.solveset(expr, x, domain=domain)
    return [not bool(solutions.is_empty)] + [bool(solutions.contains(sp.Integer(q))) for q in p["probes"]]
