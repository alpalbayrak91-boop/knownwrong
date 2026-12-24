import random
from fractions import Fraction


def _cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _eval_vec(vec, vals):
    return [Fraction(vals[c]) if isinstance(c, str) else Fraction(c) for c in vec]


def sample(rng: random.Random):
    p1 = [rng.randint(-2, 2) for _ in range(3)]
    d2 = [rng.randint(-2, 2) for _ in range(3)]
    while d2 == [0, 0, 0]:
        d2 = [rng.randint(-2, 2) for _ in range(3)]

    mode = rng.choice([
        "sym_parallel_distinct",
        "sym_parallel_distinct",
        "sym_nonparallel",
        "sym_coincident",
        "const_parallel",
        "const_skew",
    ])
    syms = ["x", "y", "z"]

    if mode in ("const_parallel", "const_skew"):
        if mode == "const_parallel":
            k = rng.choice([-2, -1, 1, 2])
            d1 = [k * c for c in d2]
        else:
            d1 = [rng.randint(-2, 2) for _ in range(3)]
            while d1 == [0, 0, 0] or _cross(d1, d2) == [0, 0, 0]:
                d1 = [rng.randint(-2, 2) for _ in range(3)]
        p2 = [p1[i] + rng.randint(-2, 2) for i in range(3)]
        return {"p1": p1, "d1": d1, "p2": p2, "d2": d2, "values": {}}

    n_sym = rng.choice([1, 2, 3])
    sym_idx = sorted(rng.sample([0, 1, 2], n_sym))
    # Avoid trivially-parallel symbolic d1 when d2 is axis-aligned and only its nonzero coord is symbolic
    if n_sym == 1 and all(d2[j] == 0 for j in range(3) if j not in sym_idx):
        other = [j for j in range(3) if j not in sym_idx][0]
        sym_idx = sorted(sym_idx + [other])

    k = rng.choice([-2, -1, 1, 2])
    target_d1 = [k * c for c in d2]
    d1 = list(target_d1)
    vals = {}
    for i in sym_idx:
        d1[i] = syms[i]
        vals[syms[i]] = target_d1[i]

    if mode == "sym_nonparallel":
        ev = _eval_vec(d1, vals)
        while ev == [0, 0, 0] or _cross(ev, d2) == [0, 0, 0]:
            for i in sym_idx:
                vals[syms[i]] = rng.randint(-3, 3)
            ev = _eval_vec(d1, vals)

    if mode == "sym_coincident":
        m = rng.choice([0, 1, -1, 2])
        p2 = [p1[i] + m * d2[i] for i in range(3)]
    else:
        p2 = [p1[i] + rng.randint(-2, 2) for i in range(3)]
        if mode == "sym_parallel_distinct":
            while _cross([p2[i] - p1[i] for i in range(3)], d2) == [0, 0, 0]:
                p2 = [p1[i] + rng.randint(-2, 2) for i in range(3)]

    return {"p1": p1, "d1": d1, "p2": p2, "d2": d2, "values": vals}


def applies(p):
    if not p["values"]:
        return False
    d1_num = _eval_vec(p["d1"], p["values"])
    d2_num = _eval_vec(p["d2"], p["values"])
    if _cross(d1_num, d2_num) != [0, 0, 0]:
        return False
    sym_nonzero = False
    for name in p["values"]:
        alt = dict(p["values"])
        alt[name] = alt[name] + 1
        if _cross(_eval_vec(p["d1"], alt), _eval_vec(p["d2"], alt)) != [0, 0, 0]:
            sym_nonzero = True
            break
    if not sym_nonzero:
        return False
    p1 = _eval_vec(p["p1"], p["values"])
    p2 = _eval_vec(p["p2"], p["values"])
    w = [p2[i] - p1[i] for i in range(3)]
    return _cross(w, d1_num) != [0, 0, 0]


def workaround(p):
    from sympy import Line, Point3D, sympify

    vals = p["values"]

    def num(c):
        return sympify(vals[c]) if isinstance(c, str) else sympify(c)

    p1 = Point3D(*[num(c) for c in p["p1"]])
    p2 = Point3D(*[num(c) for c in p["p2"]])
    d1 = [num(c) for c in p["d1"]]
    d2 = [num(c) for c in p["d2"]]
    q1 = Point3D(*[p1[i] + d1[i] for i in range(3)])
    q2 = Point3D(*[p2[i] + d2[i] for i in range(3)])
    return float(Line(p1, q1).distance(Line(p2, q2)))
