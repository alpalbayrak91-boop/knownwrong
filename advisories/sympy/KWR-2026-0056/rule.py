import ast
from fractions import Fraction
import random

SUMS = ["x**2 + x", "x**2 + 2*x", "x**2 + y**2", "x + 2"]
BASES = ["x", "2*x", "3*x", "x**2", "x*y", "x**2*y", "x*(x - 4)", "sin(x)", "sin(2*x)", "tan(x)", *SUMS]
CANCELS = {
    "x": ("x", "2*x", "3*x", "x**2", "x*y", "x**2*y", "x*(x - 4)"),
    "y": ("x*y", "x**2*y"),
    "sin(x)": ("sin(x)", "sin(2*x)", "tan(x)"),
    "cos(x)": ("tan(x)",),
}


def sample(rng: random.Random):
    base = rng.choice(BASES)
    x_pool = [0, 0, 0, 2, "1/2", 2.5] + ([-2] if base not in ("x + 2", "x**2 + 2*x") else [])
    x = rng.choice(x_pool)
    y = rng.choice([None, 0, 0, 2, -3, "1/2"])
    if "y" in base and y is None:
        y = rng.choice([0, 0, 2, -3])
    num = rng.choice([n for n in ("1", "1", "2", "x", "y", "sin(x)", "cos(x)") if base not in CANCELS.get(n, ())])
    if base in SUMS and x == 0 and num in ("1", "2", "cos(x)") and rng.random() < 0.25:
        x = 0.0
    if "y" in num and y is None and not (x == 0 and base == "x"):
        y = rng.choice([0, 2, -3])
    outer = rng.choice(["", "", "", "exp", "Abs", "1/(1 + ...)"])
    if y is None and "y" in num:
        outer = ""
    add = rng.choice(["3/7", "-2/7"]) if outer == "1/(1 + ...)" else rng.choice([0, 0, 1, 3, -2, "1/2"])
    return {
        "x": x,
        "y": y,
        "num": num,
        "base": base,
        "power": rng.choice([1, 1, 2, 3, "1/2", "3/2"]),
        "add": add,
        "factor": rng.choice([1, 1, -1, 3, "2/3"]),
        "outer": outer,
        "call": rng.choice(["Expr.evalf", "Expr.evalf", "Expr.n", "N", "Matrix.evalf", "Matrix.n"]),
        "digits": rng.choice([15, 15, 30, 50]),
        "chop": rng.random() < 0.2,
        "real": rng.random() < 0.3,
    }


def _term_zero(node, vals, in_sum=False):
    """Return True iff AST node evaluates to exact zero term-by-term in SymPy evalf."""
    if isinstance(node, ast.Constant):
        return node.value == 0 and not isinstance(node.value, float)
    if isinstance(node, ast.Name):
        v = vals.get(node.id)
        if v is None:
            return False
        return (v == 0) if in_sum else (v == 0 and not isinstance(v, float))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _term_zero(node.operand, vals, in_sum)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return _term_zero(node.left, vals, True) and _term_zero(node.right, vals, True)
        if isinstance(node.op, ast.Mult):
            return _term_zero(node.left, vals, in_sum) or _term_zero(node.right, vals, in_sum)
        if isinstance(node.op, ast.Pow):
            return _term_zero(node.left, vals, in_sum)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("sin", "tan"):
        return len(node.args) == 1 and _term_zero(node.args[0], vals, in_sum)
    return False


def applies(p):
    if "y" in (p["num"] + p["base"]) and p["y"] is None:
        return False
    vals = {"x": Fraction(p["x"]) if isinstance(p["x"], str) else p["x"]}
    if p["y"] is not None:
        vals["y"] = Fraction(p["y"]) if isinstance(p["y"], str) else p["y"]
    return _term_zero(ast.parse(p["base"], mode="eval").body, vals)


def workaround(p):
    import sympy

    def number(v):
        return sympy.Rational(v) if isinstance(v, str) else v

    x, y = (sympy.Symbol(s, real=p["real"] or None) for s in "xy")
    known = {"x": x, "y": y, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan}
    e = number(p["add"]) + number(p["factor"]) * eval(p["num"], known) * eval(p["base"], known) ** -number(p["power"])
    e = {"": sympy.sympify, "exp": sympy.exp, "Abs": sympy.Abs, "1/(1 + ...)": lambda e: 1 / (1 + e)}[p["outer"]](e)
    subs_map = {x: number(p["x"])}
    if p["y"] is not None:
        subs_map[y] = number(p["y"])
    value = e.subs(subs_map, simultaneous=True).evalf(p["digits"], chop=p["chop"])
    if value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo) or value.free_symbols:
        return "no finite value"
    return complex(value)
