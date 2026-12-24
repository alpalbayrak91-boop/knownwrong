"""solve() turns Eq(0, f) into the sum 0 - f. Taking the fraction out of this sum leaves a product, whose factors were then
read as the terms of a sum."""
from fractions import Fraction


def equation(factors, number="1/2", parameter="1", form="Eq(0, f)", function="", left=0, expand=False, options=None, real=False):
    """f = number * parameter * (x - root)**power * ... * function(x)"""
    return {"factors": factors, "number": number, "parameter": parameter, "form": form, "function": function, "left": left,
            "expand": expand, "options": options or {}, "real": real}


def cases():
    return [
        ("0 = x/2", True, equation([[0, 1]])),
        ("0 = (x - 1)*(x - 2)/2", True, equation([[1, 1], [2, 1]])),
        ("0 = (x**2 - 4*x + 4)/(4*a**2)", True, equation([[2, 2]], "1/4", "a**-2", expand=True)),
        ("0 = 3*a*(x - 5)/4", True, equation([[5, 1]], "3/4", "a")),
        ("0 = (x - 3)/(2*x)", True, equation([[3, 1], [0, -1]])),
        ("0 = log(x)/2", True, equation([], function="log")),
        ("x/2 = 0", False, equation([[0, 1]], form="Eq(f, 0)")),
        ("(x - 1)*(x - 2)/2 without Eq", False, equation([[1, 1], [2, 1]], form="f")),
        ("[0 = (x - 3)/(2*a)], a list", False, equation([[3, 1]], parameter="1/a", form="[Eq(0, f)]")),
        ("0 = 2*a*(x - 5), no fraction", False, equation([[5, 1]], "2", "a")),
        ("0 = x/2 - 3/2, a sum", False, equation([[3, 1]])),
        ("1 = x/2", False, equation([[0, 1]], left=1)),
    ]


def build(p):
    import sympy

    x = sympy.Symbol("x", real=p["real"] or None)
    f = sympy.prod([(x - root) ** power for root, power in p["factors"]])
    if p["expand"]:
        f = sympy.expand(f)
    if p["function"]:
        f = f * {"log": sympy.log(x), "sin": sympy.sin(x), "exp - 1": sympy.exp(x) - 1}[p["function"]]
    return x, sympy.Rational(p["number"]) * (f * sympy.sympify(p["parameter"]))


def observed(p):
    import sympy

    x, f = build(p)
    equation = {"Eq(0, f)": lambda: sympy.Eq(p["left"], f), "Eq(f, 0)": lambda: sympy.Eq(f, p["left"]),
                "[Eq(0, f)]": lambda: [sympy.Eq(p["left"], f)], "f": lambda: f - p["left"]}[p["form"]]()
    found = sympy.solve(equation, x, **p["options"])
    if isinstance(found, dict):                        # a single linear equation in a list
        found = [found]
    return sorted(str(sympy.simplify(s[x] if isinstance(s, dict) else s[0] if isinstance(s, tuple) else s)) for s in found)


def expected(p):
    if p["left"]:                                      # number * (x - root) = left
        [[root, power]] = p["factors"]
        return [str(root + Fraction(p["left"]) / Fraction(p["number"]))]
    # A product is 0 where one of its factors is 0 and none is infinite.
    zeros = {root for root, power in p["factors"] if power > 0} - {root for root, power in p["factors"] if power < 0}
    return sorted({str(z) for z in zeros} | set({"": [], "log": ["1"], "sin": ["0", "pi"], "exp - 1": ["0"]}[p["function"]]))
