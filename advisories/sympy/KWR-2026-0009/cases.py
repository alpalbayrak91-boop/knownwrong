"""sympy.ask(Q.integer(...)) wrongly reports quotients of integers as integers."""


def cases():
    return [
        ("x/y with integer x, y", True, {"expr": "x/y", "assumptions": ["x", "y"]}),
        ("1/x with integer x", True, {"expr": "1/x", "assumptions": ["x"]}),
        ("2/x with integer x", True, {"expr": "2/x", "assumptions": ["x"]}),
        ("x/y with integer x, y and y nonzero", True, {"expr": "x/y", "assumptions": ["x", "y"]}),
        ("x*y with integer x, y", False, {"expr": "x*y", "assumptions": ["x", "y"]}),
        ("x + y with integer x, y", False, {"expr": "x + y", "assumptions": ["x", "y"]}),
        ("x**2 with integer x", False, {"expr": "x**2", "assumptions": ["x"]}),
    ]


def expected(p):
    # The question is whether the expression is an integer for *every* assignment of the
    # integer symbols. A quotient x/y (or 1/x, 2/x) is not an integer for all integer
    # assignments: take x = 1, y = 2 (or x = 2 for 1/x), giving 1/2. So the only sound
    # answer is None ("unknown"), never True. Products, sums and powers of integers are
    # always integers, so those are True.
    expr = p["expr"]
    if "/" in expr:
        return None
    return True


def observed(p):
    from sympy import Symbol, ask, Q
    syms = {name: Symbol(name, integer=True) for name in p["assumptions"]}
    expr = eval(p["expr"], {"__builtins__": {}}, syms)
    assumption = None
    for name in p["assumptions"]:
        q = Q.integer(syms[name])
        assumption = q if assumption is None else assumption & q
    return ask(Q.integer(expr), assumption)
