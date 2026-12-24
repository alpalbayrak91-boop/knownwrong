import random


def sample(rng: random.Random):
    order = rng.choice([1, 1, 2])
    if order == 1:
        r1 = rng.choice([-3, -2, -1, 2, 3])
        c = [-r1, 1]
    else:
        r1 = rng.choice([-2, 2, 3])
        r2 = rng.choice([-2, 2, 3])
        c = [r1 * r2, -(r1 + r2), 1]
    deg = rng.choice([0, 0, 1, 1, 2, 3])
    if deg == 0:
        rhs = [rng.choice([0, 1, -2, 3])]
    else:
        rhs = [rng.randint(-2, 2) for _ in range(deg)] + [rng.choice([-2, -1, 1, 2])]
    fn = rng.choice(["rsolve", "rsolve", "rsolve_hyper"])
    if fn == "rsolve" and rng.random() < 0.25:
        init = [rng.randint(-2, 2) for _ in range(order)]
    else:
        init = None
    return {"fn": fn, "c": c, "rhs": rhs, "init": init}


def applies(p):
    rhs = p["rhs"]
    deg = len(rhs) - 1
    while deg > 0 and rhs[deg] == 0:
        deg -= 1
    return deg >= 1


def workaround(p):
    import sympy as sp
    n = sp.Symbol("n")
    c, rhs = p["c"], p["rhs"]
    hom = sp.rsolve_hyper(c, sp.Integer(0), n, symbols=False)
    poly_rhs = sum(rhs[i] * (n ** i) for i in range(len(rhs)))
    part = sp.rsolve_poly(c, poly_rhs, n)
    sol = hom + part
    if p["init"] is not None:
        consts = sorted([s for s in sol.free_symbols if s != n], key=lambda s: s.name)
        eqs = [sp.Eq(sol.subs(n, k), v) for k, v in enumerate(p["init"])]
        vals = sp.solve(eqs, consts, dict=True)[0]
        sol = sol.subs(vals)
    sol_eval = sol.subs({s: 1 for s in sol.free_symbols if s != n})
    residuals = []
    for k in range(4):
        res = sum(c[i] * sol_eval.subs(n, k + i) for i in range(len(c)))
        rhs_k = sum(rhs[i] * (k ** i) for i in range(len(rhs)))
        residuals.append(str(sp.expand(res - rhs_k)))
    if p["init"] is not None:
        for k, val in enumerate(p["init"]):
            residuals.append(str(sp.expand(sol_eval.subs(n, k) - val)))
    return residuals
