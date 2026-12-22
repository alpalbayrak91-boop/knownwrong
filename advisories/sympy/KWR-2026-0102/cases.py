"""sympy.ask(Q.integer(Abs(x)), ~Q.integer(x)) wrongly returns False.

The Abs handler for the Integer predicate returned False whenever the argument
was not known to be an integer.  But ~Q.integer(x) does not assume x is real:
x = 3 + 4*I is not an integer, yet Abs(x) = 5 is an integer.  So the query is
undecided and the correct answer is None (unknown), not False.
"""


def cases():
    return [
        ("Abs of non-integer x", True, {"assumption": "not_integer"}),
        ("Abs of non-integer negative x", True, {"assumption": "not_integer_neg"}),
        ("Abs of non-integer positive x", True, {"assumption": "not_integer_pos"}),
        ("Abs of integer x", False, {"assumption": "integer"}),
        ("Abs of positive x", False, {"assumption": "positive"}),
        ("Abs of real x", False, {"assumption": "real"}),
    ]


def observed(p):
    from sympy import ask, Q, Abs, Symbol
    x = Symbol("x")
    a = p["assumption"]
    if a == "not_integer":
        return str(ask(Q.integer(Abs(x)), ~Q.integer(x)))
    if a == "not_integer_neg":
        return str(ask(Q.integer(Abs(x)), ~Q.integer(x) & Q.negative(x)))
    if a == "not_integer_pos":
        return str(ask(Q.integer(Abs(x)), ~Q.integer(x) & Q.positive(x)))
    if a == "integer":
        return str(ask(Q.integer(Abs(x)), Q.integer(x)))
    if a == "positive":
        return str(ask(Q.integer(Abs(x)), Q.positive(x)))
    if a == "real":
        return str(ask(Q.integer(Abs(x)), Q.real(x)))
    raise ValueError(a)


def expected(p):
    # The question is whether |x| is an integer given only the stated assumption.
    # - If x is known to be an integer, |x| is an integer: True.
    # - If x is only known to be positive or real, |x| may or may not be an
    #   integer (x = 2 vs x = 1/2), so the answer is unknown: None.
    # - If x is only known to be a non-integer, the assumption does not fix the
    #   answer: x = 3 + 4*I is not an integer but Abs(x) = 5 is an integer,
    #   while x = 1/2 is not an integer and Abs(x) = 1/2 is not either.  Both
    #   satisfy ~Q.integer(x), so the answer is unknown: None.
    a = p["assumption"]
    if a == "integer":
        return "True"
    return "None"
