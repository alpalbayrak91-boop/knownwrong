"""parse_expr drops assumptions on a local_dict Symbol placed before '(' with implicit multiplication."""


def cases():
    return [
        ("real local Symbol, implicit_multiplication_application", True,
         {"name": "x", "expr": "x(1+2*x)", "assumption": "real",
          "trans": "ima", "c": 1, "k": 2, "value": 2}),
        ("positive local Symbol, implicit_multiplication", True,
         {"name": "y", "expr": "y(2+y)", "assumption": "positive",
          "trans": "im", "c": 2, "k": 1, "value": 3}),
        ("integer local Symbol with space before '('", True,
         {"name": "a", "expr": "a (3+a)", "assumption": "integer",
          "trans": "ima", "c": 3, "k": 1, "value": 4}),
        ("explicit multiplication with real local Symbol", False,
         {"name": "x", "expr": "x*(1+2*x)", "assumption": "real",
          "trans": "ima", "c": 1, "k": 2, "value": 2}),
        ("implicit multiplication with plain local Symbol", False,
         {"name": "x", "expr": "x(1+2*x)", "assumption": "plain",
          "trans": "ima", "c": 1, "k": 2, "value": 2}),
        ("parenthesised factor before real Symbol", False,
         {"name": "x", "expr": "(1+2*x)x", "assumption": "real",
          "trans": "ima", "c": 1, "k": 2, "value": 2}),
        ("explicit multiplication without implicit transformations", False,
         {"name": "x", "expr": "x*(1+2*x)", "assumption": "real",
          "trans": "std", "c": 1, "k": 2, "value": 3}),
    ]


def _make_symbol(name, assumption):
    from sympy import Symbol

    if assumption == "real":
        return Symbol(name, real=True)
    if assumption == "positive":
        return Symbol(name, positive=True)
    if assumption == "integer":
        return Symbol(name, integer=True)
    if assumption == "noncommutative":
        return Symbol(name, commutative=False)
    return Symbol(name)


def observed(p):
    from sympy.parsing.sympy_parser import (
        implicit_multiplication,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    name = p["name"]
    sym = _make_symbol(name, p["assumption"])
    trans = standard_transformations
    if p["trans"] == "ima":
        trans = trans + (implicit_multiplication_application,)
    elif p["trans"] == "im":
        trans = trans + (implicit_multiplication,)
    parsed = parse_expr(p["expr"], transformations=trans, local_dict={name: sym})
    return str(parsed.subs(sym, p["value"]))


def expected(p):
    n = p["value"]
    return str(n * (p["c"] + p["k"] * n))
