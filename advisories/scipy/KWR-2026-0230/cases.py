"""fisher_exact uses a 1e-4 relative tolerance in two-sided mode, returning 1.0 near the mode or including more probable opposite-tail tables."""
import math


def cases():
    return [
        ("reported issue table (near mode)", True,
         {"table": [[345, 455], [260, 345]], "alternative": "two-sided"}),
        ("near second mode, a=200", True,
         {"table": [[200, 200], [198, 200]], "alternative": "two-sided"}),
        ("near mode boundary, a=100 (rel=1e-4)", True,
         {"table": [[100, 100], [98, 100]], "alternative": "two-sided"}),
        ("opposite-tail near tie, non-mode (rel=3.87e-5)", True,
         {"table": [[167, 30], [63, 36]], "alternative": "two-sided"}),
        ("opposite-tail near tie, non-mode (rel=1.54e-5)", True,
         {"table": [[87, 71], [150, 78]], "alternative": "two-sided"}),
        ("outside mode tolerance, a=99 (rel=1.02e-4)", False,
         {"table": [[99, 99], [97, 99]], "alternative": "two-sided"}),
        ("outside mode tolerance, a=20", False,
         {"table": [[20, 20], [18, 20]], "alternative": "two-sided"}),
        ("observed count is exactly the mode", False,
         {"table": [[200, 200], [199, 200]], "alternative": "two-sided"}),
        ("same affected table, greater tail", False,
         {"table": [[200, 200], [198, 200]], "alternative": "greater"}),
        ("same affected table, less tail", False,
         {"table": [[200, 200], [198, 200]], "alternative": "less"}),
    ]


def expected(p):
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

    return numerator / math.comb(n1 + n2, N)


def observed(p):
    from scipy.stats import fisher_exact
    return float(fisher_exact(p["table"], alternative=p["alternative"])[1])
