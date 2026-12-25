import random
from fractions import Fraction


def sample(rng: random.Random):
    while True:
        roots = rng.sample([0, 0, 1, 2, 3, 5, -1, -4], 3)
        factors = rng.choice([
            [[roots[0], 1]],
            [[roots[0], 1]],
            [[0, 1]],
            [[roots[0], 1], [roots[1], 1]],
            [[roots[0], 2]],
            [[roots[0], 1], [roots[1], -1]],
            [[roots[0], 1], [roots[1], 1], [roots[2], 1]],
        ])
        p = {
            "factors": factors,
            "number": rng.choice(["1/2", "1/2", "1/3", "3/4", "-1/2", "-2/3", "1", "2", "-3"]),
            "parameter": rng.choice(["1", "1", "a", "1/a", "a**-2", "sqrt(a)", "a + 1", "1/(a + b)", "pi", "sqrt(2)"]),
            "form": rng.choice(["Eq(0, f)", "Eq(0, f)", "Eq(0, f)", "Eq(f, 0)", "[Eq(0, f)]", "f"]),
            "function": "",
            "left": 0,
            "expand": rng.random() < 0.25,
            "options": rng.choice([{}, {}, {"dict": True}, {"simplify": False}, {"check": False}]),
            "real": rng.random() < 0.3,
        }
        if len({r for r, _ in factors}) < len(factors) or (p["expand"] and factors[-1][1] < 0):
            continue
        if rng.random() < 0.15:
            fn = rng.choice(["log", "sin", "exp - 1"])
            if fn == "exp - 1" and rng.random() < 0.4:
                p.update(factors=[[rng.choice([1, 2, -1]), 1]], function=fn, expand=False)
            else:
                p.update(factors=[], function=fn, expand=False)
        elif len(factors) == 1 and factors[0][1] == 1 and p["parameter"] == "1" and rng.random() < 0.3:
            p.update(left=rng.choice([1, 2, -3]))
        raises = factors == [[0, 1]] and p["number"] == "-1/2" and p["parameter"] == "1"
        powers = (
            len(factors) == 1
            and factors[0][1] == 2
            and (not p["expand"] or factors[0][0] == 0)
            and "1/" in p["number"]
            and p["parameter"] in ("1", "sqrt(a)", "sqrt(2)")
        )
        if p["function"] or (not raises and not powers):
            return p


def applies(p):
    if p["form"] != "Eq(0, f)" or p["left"] or Fraction(p["number"]).denominator == 1:
        return False
    factors = p["factors"]
    fn = p["function"]
    if fn:
        a_sum = fn == "exp - 1" and not factors
    elif p["expand"]:
        a_sum = any(r != 0 for r, _ in factors)
    else:
        a_sum = len(factors) == 1 and factors[0][0] != 0 and factors[0][1] == 1
    return not (a_sum and p["parameter"] == "1")


def workaround(p):
    import sympy

    x = sympy.Symbol("x", real=p["real"] or None)
    f = sympy.prod([(x - root) ** power for root, power in p["factors"]])
    if p["expand"]:
        f = sympy.expand(f)
    if p["function"]:
        f = f * {"log": sympy.log(x), "sin": sympy.sin(x), "exp - 1": sympy.exp(x) - 1}[p["function"]]
    f = sympy.Rational(p["number"]) * (f * sympy.sympify(p["parameter"]))
    both = [sympy.solve(sympy.Eq(f, 0), x, **p["options"]), sympy.solve(f, x, **p["options"])]
    first, second = (sorted(str(sympy.simplify(s[x] if isinstance(s, dict) else s)) for s in found) for found in both)
    return first if first == second else [first, second]
