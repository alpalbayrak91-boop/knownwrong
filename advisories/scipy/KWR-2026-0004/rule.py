"""Rule for KWR-2026-0004: truncnorm.stats/var/std/moment with array bounds."""
import math


def _std_var(a, b):
    phi = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    Phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    z = Phi(b) - Phi(a)
    m = (phi(a) - phi(b)) / z
    return 1.0 + (a * phi(a) - b * phi(b)) / z - m * m


def sample(rng):
    fn = rng.choice(["stats", "stats", "var", "std", "moment"])
    loc = rng.choice([0.0, 0.0, -2.0, 5.0])
    scale = rng.choice([1.0, 1.0, 0.5, 2.0])
    shape_kind = rng.choice(["scalar", "len1", "vec2", "vec3", "vec4"])

    if shape_kind == "scalar":
        a = round(rng.uniform(-4.0, 1.0), 2)
        b = round(a + rng.uniform(1.0, 5.0), 2)
    elif shape_kind == "len1":
        a0 = round(rng.uniform(-4.0, 1.0), 2)
        a = [a0]
        b = [round(a0 + rng.uniform(1.0, 5.0), 2)]
    else:
        n = {"vec2": 2, "vec3": 3, "vec4": 4}[shape_kind]
        # Sample intervals whose pooled variance 1 + sum(var_i - 1) > 0.05
        # so affected releases fail silently (no RuntimeWarning from negative power).
        while True:
            a = [round(rng.uniform(-5.0, -1.2), 2) for _ in range(n)]
            b = [round(rng.uniform(1.2, 5.0), 2) for _ in range(n)]
            pooled = 1.0 + sum(_std_var(ai, bi) - 1.0 for ai, bi in zip(a, b))
            if pooled > 0.05:
                break

    p = {"fn": fn, "a": a, "b": b, "loc": loc, "scale": scale}
    if fn == "stats":
        p["moments"] = rng.choice(["m", "v", "mv"])
    elif fn == "moment":
        p["n"] = 2
    return p


def applies(p):
    a = p["a"]
    if not isinstance(a, (list, tuple)) or len(a) < 2:
        return False
    fn = p.get("fn", "stats")
    if fn == "stats" and p.get("moments") == "m":
        return False
    return True


def workaround(p):
    from scipy.stats import truncnorm

    fn = p.get("fn", "stats")
    loc = p.get("loc", 0.0)
    scale = p.get("scale", 1.0)
    a, b = p["a"], p["b"]

    def call_one(ai, bi):
        if fn == "var":
            return float(truncnorm.var(ai, bi, loc=loc, scale=scale))
        if fn == "std":
            return float(truncnorm.std(ai, bi, loc=loc, scale=scale))
        if fn == "moment":
            return float(truncnorm.moment(p["n"], ai, bi, loc=loc, scale=scale))
        res = truncnorm.stats(ai, bi, loc=loc, scale=scale, moments=p["moments"])
        if isinstance(res, tuple):
            return [float(v) for v in res]
        return float(res)

    if not isinstance(a, (list, tuple)):
        return call_one(a, b)

    items = [call_one(ai, bi) for ai, bi in zip(a, b)]
    if fn == "stats" and p.get("moments") == "mv":
        return [[x[0] for x in items], [x[1] for x in items]]
    return items
