"""sympy.ask(Q.real(I*x)) says False for a real symbol x that may be zero.

0 is real, so I*x is real whenever x == 0, and I*x is not real when x != 0.
A real symbol without a nonzero assumption may be either, so the correct
answer is None (unknown), not False.
"""


def cases():
    return [
        ("real symbol, I*x", True, {"assumptions": {"real": True}, "expr": "I*x"}),
        ("real symbol, 2*I*x", True, {"assumptions": {"real": True}, "expr": "2*I*x"}),
        ("real symbol, x*I", True, {"assumptions": {"real": True}, "expr": "x*I"}),
        ("nonzero real symbol, I*x", False, {"assumptions": {"real": True, "nonzero": True}, "expr": "I*x"}),
        ("positive real symbol, I*x", False, {"assumptions": {"real": True, "positive": True}, "expr": "I*x"}),
        ("plain symbol, I*x", False, {"assumptions": {}, "expr": "I*x"}),
    ]


def observed(p):
    from sympy import ask, Q, I, Symbol
    x = Symbol("x", **p["assumptions"])
    return str(ask(Q.real(eval(p["expr"], {"I": I, "x": x}))))


def expected(p):
    # SymPy's assumption system answers True/False only when the predicate holds
    # for every value allowed by the assumptions, and None otherwise.
    # I*x is real exactly when x == 0 (since I*x is purely imaginary otherwise).
    # So the answer is True only if x is forced to be zero, False only if x is
    # forced to be nonzero, and None when x may or may not be zero.
    a = p["assumptions"]
    if a.get("zero"):
        return "True"
    if a.get("nonzero") or a.get("positive") or a.get("negative"):
        return "False"
    return "None"
