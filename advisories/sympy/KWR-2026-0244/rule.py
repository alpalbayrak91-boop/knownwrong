import random


def _poly_from_roots(roots, lead=1):
    p = [lead]
    for r in roots:
        nxt = [0] * (len(p) + 1)
        for i, a in enumerate(p):
            nxt[i] -= a * r
            nxt[i + 1] += a
        p = nxt
    return p


def _strip_trailing_zeros(seq):
    end = len(seq)
    while end > 1 and seq[end - 1] == 0:
        end -= 1
    return seq[:end]


def sample(rng: random.Random):
    fn = rng.choice(["rsolve", "rsolve", "rsolve_hyper"])
    kind = rng.choice([
        "order1",
        "order1_non_monic",
        "order2",
        "order2_non_monic",
        "eigen_linear",
        "trailing_zero_rhs",
        "trailing_zero_c_rsolve",
        "root_one_safe",
    ])
    pool = [-3, -2, -1, 2, 3, 4]

    if kind == "order1":
        c = _poly_from_roots([rng.choice(pool)], lead=1)
        deg = rng.choice([0, 1, 1, 2, 3, 4])
    elif kind == "order1_non_monic":
        c = _poly_from_roots([rng.choice(pool)], lead=rng.choice([-3, -2, 2, 3]))
        deg = rng.choice([0, 1, 1, 2, 3])
    elif kind == "order2":
        r1 = rng.choice(pool)
        r2 = rng.choice([x for x in pool if x != r1])
        c = _poly_from_roots([r1, r2], lead=1)
        deg = rng.choice([0, 1, 1, 2, 3])
    elif kind == "order2_non_monic":
        r1 = rng.choice([-2, 2, 3])
        r2 = rng.choice([x for x in [-2, 2, 3] if x != r1])
        c = _poly_from_roots([r1, r2], lead=rng.choice([-2, 2, 3]))
        deg = rng.choice([0, 1, 2])
    elif kind == "eigen_linear":
        c = rng.choice([[-3, -2, 1], [-8, -2, 1], [-6, 4, -2], [-16, -4, 2]])
        deg = 1
    elif kind == "trailing_zero_rhs":
        c = _poly_from_roots([rng.choice(pool)], lead=rng.choice([-2, 1, 2]))
        deg = 0
    elif kind == "trailing_zero_c_rsolve":
        fn = "rsolve"
        c = _poly_from_roots([rng.choice(pool)], lead=rng.choice([-2, 1, 2])) + [0]
        deg = rng.choice([0, 1, 2])
    else:
        c = rng.choice([[-1, 1], [2, -2]])
        deg = rng.choice([0, 1])

    if deg == 0:
        val = rng.choice([0, 1, 2, 3]) if kind == "root_one_safe" else rng.choice([0, 1, -2, 3])
        rhs = [val]
        if kind == "trailing_zero_rhs":
            rhs = rhs + [0] * rng.choice([1, 2, 3])
    else:
        rhs = [rng.randint(-2, 2) for _ in range(deg)] + [rng.choice([-2, -1, 1, 2])]

    if fn == "rsolve" and kind != "trailing_zero_c_rsolve" and rng.random() < 0.30:
        eff_order = len(_strip_trailing_zeros(c)) - 1
        init = [rng.randint(-2, 2) for _ in range(eff_order)]
    else:
        init = None
    return {"fn": fn, "c": c, "rhs": rhs, "init": init}


def applies(p):
    c = _strip_trailing_zeros(p["c"])
    if len(c) < 2 or c[0] == 0:
        return False
    sum_c = sum(c)
    if sum_c == 0:
        return False
    rhs = _strip_trailing_zeros(p["rhs"])
    deg = len(rhs) - 1
    if deg < 1:
        return False
    for k in range(deg + 1):
        p_k = sum(rhs[d] * (k ** d) for d in range(deg + 1))
        lhs_k = sum(
            c[j] * sum(rhs[d] * ((k + j) ** d) for d in range(deg + 1))
            for j in range(len(c))
        )
        if lhs_k != sum_c * p_k:
            return True
    return False


def workaround(p):
    import sympy as sp
    n = sp.Symbol("n")
    c = _strip_trailing_zeros(p["c"])
    rhs = p["rhs"]
    hom = sp.rsolve_hyper(c, sp.Integer(0), n, symbols=False)
    poly_rhs = sum(rhs[i] * (n ** i) for i in range(len(rhs)))
    part = sp.rsolve_poly(c, poly_rhs, n)
    if hom is None or part is None:
        return ["None"]
    sol = hom + part
    if p["init"] is not None:
        consts = sorted([s for s in sol.free_symbols if s != n], key=lambda s: s.name)
        eqs = [sp.Eq(sol.subs(n, k), v) for k, v in enumerate(p["init"])]
        sols = sp.solve(eqs, consts, dict=True)
        if not sols:
            return ["None"]
        sol = sol.subs(sols[0])
    sol_eval = sol.subs({s: 1 for s in sol.free_symbols if s != n})
    residuals = []
    for k in range(4):
        res = sum(p["c"][i] * sol_eval.subs(n, k + i) for i in range(len(p["c"])))
        rhs_k = sum(rhs[i] * (k ** i) for i in range(len(rhs)))
        residuals.append(str(sp.expand(res - rhs_k)))
    if p["init"] is not None:
        for k, val in enumerate(p["init"]):
            residuals.append(str(sp.expand(sol_eval.subs(n, k) - val)))
    return residuals
