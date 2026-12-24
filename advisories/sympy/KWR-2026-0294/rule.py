import random


def sample(rng: random.Random):
    name = rng.choice(["x", "y", "a", "theta", "x_1"])
    assumption = rng.choice(["plain", "real", "positive", "integer", "noncommutative"])
    trans = rng.choice(["ima", "im", "std"])
    c = rng.randint(1, 5)
    k = rng.randint(0, 4)
    val = rng.randint(1, 5)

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
        "form": form,
        "c": c,
        "k": k,
        "value": val,
    }


def applies(p):
    return (
        p["assumption"] != "plain"
        and p["trans"] in ("ima", "im")
        and p["form"] in ("before", "before_space")
    )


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
