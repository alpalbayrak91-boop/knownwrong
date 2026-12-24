import random

SUMS = ["x**2 + x", "x**2 + y**2", "x + 2"]
BASES = ["x", "x", "2*x", "x*y", "x*(x - 4)", "sin(x)", "tan(x)", *SUMS]
CANCELS = {"x": ("x", "2*x", "x*y", "x*(x - 4)"), "y": ("x*y",), "sin(x)": ("sin(x)", "tan(x)"), "cos(x)": ("tan(x)",)}


def sample(rng: random.Random):
    # Not drawn: 0.0 unless the base is a sum (raises ZeroDivisionError), and bases whose terms cancel, such as x - 1 at 1
    # (about 1e135 instead of zoo in every release); for the same reason 1/(1 + ...) gets summands that cannot cancel.
    base = rng.choice(BASES)
    x = rng.choice([0, 0, 0, 2, "1/2", 2.5] + [-2] * (base != "x + 2"))
    y = rng.choice([0, 0, 2, -3, "1/2"])
    if base in SUMS and x == 0 and rng.random() < 0.3:
        x = 0.0
    p = {"x": x, "y": y, "num": rng.choice([n for n in ("1", "1", "x", "y", "sin(x)", "cos(x)") if base not in CANCELS.get(n, ())]),
         "base": base, "power": rng.choice([1, 1, 2, 3, "1/2", "3/2"]), "add": rng.choice([0, 0, 1, 3, -2, "1/2"]),
         "factor": rng.choice([1, 1, -1, 3, "2/3"]), "outer": rng.choice(["", "", "", "exp", "Abs", "1/(1 + ...)"]),
         "call": rng.choice(["Expr.evalf", "Expr.evalf", "Expr.n", "N", "Matrix.evalf", "Matrix.n"]),
         "digits": rng.choice([15, 15, 30, 50]), "chop": rng.random() < 0.2, "real": rng.random() < 0.3}
    if p["outer"] == "1/(1 + ...)":
        p["add"] = rng.choice(["3/7", "-2/7"])
    if x == 0 and base == "x" and p["num"] == "y" and rng.random() < 0.5:
        p.update(y=None, outer="")                     # y keeps its name
    return p


def applies(p):
    if "y" in p["num"] + p["base"] and p["y"] is None:
        return False
    zero = {name for name in "xy" if p[name] == 0}
    needs = {"x": "x", "2*x": "x", "x*(x - 4)": "x", "sin(x)": "x", "tan(x)": "x", "x**2 + x": "x", "x**2 + y**2": "xy"}
    return bool(zero) if p["base"] == "x*y" else p["base"] in needs and zero >= set(needs[p["base"]])


def workaround(p):
    import sympy

    def number(v):
        return sympy.Rational(v) if isinstance(v, str) else v

    x, y = (sympy.Symbol(s, real=p["real"] or None) for s in "xy")
    known = {"x": x, "y": y, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan}
    e = number(p["add"]) + number(p["factor"]) * eval(p["num"], known) * eval(p["base"], known) ** -number(p["power"])
    e = {"": sympy.sympify, "exp": sympy.exp, "Abs": sympy.Abs, "1/(1 + ...)": lambda e: 1 / (1 + e)}[p["outer"]](e)
    value = e.subs({x: number(p["x"]), y: number(p["y"])}, simultaneous=True).evalf(p["digits"], chop=p["chop"])
    return "no finite value" if value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo) else complex(value)
