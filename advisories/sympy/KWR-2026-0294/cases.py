"""parse_expr mixes a real local_dict Symbol with a plain namesake (issue #19501)."""


def cases():
    return [
        ("real local Symbol, implicit x(...)", True,
         {"name": "x", "expr": "x(1+2*x)", "real": True,
          "implicit": True, "c": 1, "k": 2, "value": 2}),
        ("real local Symbol y, implicit y(...)", True,
         {"name": "y", "expr": "y(2+y)", "real": True,
          "implicit": True, "c": 2, "k": 1, "value": 3}),
        ("real local Symbol a, implicit a(...)", True,
         {"name": "a", "expr": "a(3+a)", "real": True,
          "implicit": True, "c": 3, "k": 1, "value": 4}),
        ("explicit multiplication with real local Symbol", False,
         {"name": "x", "expr": "x*(1+2*x)", "real": True,
          "implicit": True, "c": 1, "k": 2, "value": 2}),
        ("implicit multiplication with a plain local Symbol", False,
         {"name": "x", "expr": "x(1+2*x)", "real": False,
          "implicit": True, "c": 1, "k": 2, "value": 2}),
        ("parenthesised factor before the real Symbol", False,
         {"name": "x", "expr": "(1+2*x)x", "real": True,
          "implicit": True, "c": 1, "k": 2, "value": 2}),
        ("explicit multiplication without implicit transformations", False,
         {"name": "x", "expr": "x*(1+2*x)", "real": True,
          "implicit": False, "c": 1, "k": 2, "value": 3}),
    ]


def observed(p):
    from sympy import Symbol, var
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations,
        implicit_multiplication_application)

    name = p["name"]
    sym = var(name, real=True) if p["real"] else Symbol(name)
    transformations = standard_transformations
    if p["implicit"]:
        transformations += (implicit_multiplication_application,)
    parsed = parse_expr(p["expr"], transformations=transformations,
                        local_dict={name: sym})

    # On affected releases this substitution leaves a plain namesake behind.
    # Serialising that algebraic result avoids turning the evidence into an
    # exception; fixed releases produce the expected integer string.
    return str(parsed.subs(sym, p["value"]))


def expected(p):
    # The implicit-multiplication documentation says that "2x" should be
    # interpreted as "2*x".  Thus each expression here, in either factor
    # order, means n*(c + k*n), with n replaced by the requested value.
    n = p["value"]
    return str(n * (p["c"] + p["k"] * n))
