"""sympy Sum.expand() splits convergent infinite sums into divergent pieces (issue #21151)."""
import math


def cases():
    return [
        ("convergent sum, 3/(4k)", True, {"a": 3, "b": 4, "lo": 1}),
        ("convergent sum, 1/(2k)", True, {"a": 1, "b": 2, "lo": 1}),
        ("convergent sum, 5/(6k)", True, {"a": 5, "b": 6, "lo": 2}),
        ("finite sum, 3/(4k)", False, {"a": 3, "b": 4, "lo": 1, "hi": 10}),
        ("finite sum, 1/(2k)", False, {"a": 1, "b": 2, "lo": 1, "hi": 5}),
        ("finite sum, 5/(6k)", False, {"a": 5, "b": 6, "lo": 2, "hi": 7}),
        ("infinite sum of a single convergent term", False, {"a": 3, "b": 4, "lo": 1, "single": True}),
    ]


def observed(p):
    from sympy import Sum, log, oo, Rational, Symbol
    k = Symbol("k")
    a, b, lo = p["a"], p["b"], p["lo"]
    hi = p.get("hi", oo)
    if p.get("single"):
        # Summand is a single term that converges on its own: 1/k**2.
        expr = Sum(Rational(a, b) / k ** 2, (k, lo, hi))
    else:
        expr = Sum(-log(1 + Rational(a, b) / k) + Rational(a, b) / k, (k, lo, hi))
    expanded = expr.expand()
    # Count how many separate Sum objects the expansion produced.
    return int(expanded.count(Sum))


def expected(p):
    # A convergent infinite sum must stay a single Sum object after expand():
    # splitting it into -Sum(log(1 + a/(b*k))) + Sum(a/(b*k)) produces two
    # divergent series (the second is a harmonic series), which is not a valid
    # rearrangement.  A finite sum may legitimately be split into two Sums.
    # A single convergent term has nothing to split, so it stays one Sum.
    # So the correct number of Sum objects is 1 for infinite limits and 2 for
    # finite limits.
    if "hi" in p:
        return 2
    return 1
