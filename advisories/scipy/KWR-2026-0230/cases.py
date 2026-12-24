"""fisher_exact mistakes a near-tie with the mode for an exact tie and returns p=1.0."""
import math


def cases():
    # For [[a, a], [a-2, a]], the mode is a-1 and
    # pmf(a) / pmf(a-1) = 1 - 1/a**2. Thus a=200 and a=300 enter
    # the old 1e-4 shortcut, while a=20 does not.
    return [
        ("reported issue table", True,
         {"table": [[345, 455], [260, 345]], "alternative": "two-sided"}),
        ("near second mode, a=200", True,
         {"table": [[200, 200], [198, 200]], "alternative": "two-sided"}),
        ("near second mode, a=300", True,
         {"table": [[300, 300], [298, 300]], "alternative": "two-sided"}),
        ("same construction but outside the relative tolerance", False,
         {"table": [[20, 20], [18, 20]], "alternative": "two-sided"}),
        ("observed count is exactly the mode", False,
         {"table": [[200, 200], [199, 200]], "alternative": "two-sided"}),
        ("same affected table, greater tail", False,
         {"table": [[200, 200], [198, 200]], "alternative": "greater"}),
        ("same affected table, less tail", False,
         {"table": [[200, 200], [198, 200]], "alternative": "less"}),
    ]


def expected(p):
    # With fixed margins, the upper-left count k has probability proportional to
    # C(n1, k) * C(n2, N-k). The documented two-sided rule sums the probabilities
    # of tables whose probability is less than or equal to the observed table's.
    # Integer weights make that comparison exact, including possible ties.
    (a, b), (c, d) = p["table"]
    n1, n2 = a + b, c + d
    N = a + c
    lo = max(0, N - n2)
    hi = min(n1, N)
    weights = {
        k: math.comb(n1, k) * math.comb(n2, N - k)
        for k in range(lo, hi + 1)
    }

    if p["alternative"] == "two-sided":
        numerator = sum(w for w in weights.values() if w <= weights[a])
    elif p["alternative"] == "greater":
        numerator = sum(weights[k] for k in range(a, hi + 1))
    else:
        numerator = sum(weights[k] for k in range(lo, a + 1))

    # Vandermonde's identity makes this denominator the sum of all weights.
    return numerator / math.comb(n1 + n2, N)


def observed(p):
    from scipy.stats import fisher_exact
    return float(fisher_exact(p["table"], alternative=p["alternative"])[1])
