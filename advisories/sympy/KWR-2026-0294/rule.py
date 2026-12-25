import random
import re


def sample(rng: random.Random):
    name = rng.choice(["x", "y", "a", "theta", "x_1"])
    assumption = rng.choice(["plain", "real", "positive", "integer", "noncommutative"])
    trans = rng.choice(["ima", "im", "std"])
    val = rng.randint(0, 5)
    if rng.random() < 0.15 and val > 0:
        k = rng.randint(1, 3)
        c = -k * val
    else:
        c = rng.randint(1, 5)
        k = rng.randint(0, 4)

    if trans == "std":
        form = "explicit"
    else:
        form = rng.choice(["before", "before_space", "explicit", "after"])

    inner = f"{c}+{k}*{name}" if k else f"{c}"
    if form == "before":
        expr = f"{name}({inner})"
    elif form == "before_space":
        expr = f"{name} ({inner})"
    elif form == "explicit":
        expr = f"{name}*({inner})"
    else:
        expr = f"({inner}){name}"

    return {
        "name": name,
        "expr": expr,
        "assumption": assumption,
        "trans": trans,
        "c": c,
        "k": k,
        "value": val,
    }


def applies(p):
    if p["assumption"] == "plain" or p["trans"] not in ("ima", "im"):
        return False
    if p["c"] + p["k"] * p["value"] == 0:
        return False
    pattern = rf"\b{re.escape(p['name'])}\s*\("
    return re.search(pattern, p["expr"]) is not None


def workaround(p):
    from sympy import Symbol
    from sympy.parsing.sympy_parser import (
        implicit_multiplication,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    name = p["name"]
    assump = p["assumption"]
    kwargs = {
        "real": {"real": True},
        "positive": {"positive": True},
        "integer": {"integer": True},
        "noncommutative": {"commutative": False},
    }.get(assump, {})
    sym = Symbol(name, **kwargs)
    if p["trans"] == "ima":
        trans = (implicit_multiplication_application,) + standard_transformations
    elif p["trans"] == "im":
        trans = (implicit_multiplication,) + standard_transformations
    else:
        trans = standard_transformations
    parsed = parse_expr(p["expr"], transformations=trans, local_dict={name: sym})
    return str(parsed.subs(sym, p["value"]))
