"""fisher_exact inflates two-sided p-values via a 1e-4 relative tolerance near the mode and in the opposite tail."""
import math


def cases():
    return [
        ("reported issue table near mode", True,
         {"table": [[345, 455], [260, 345]], "alternative": "two-sided"}),
        ("near mode, a=200", True,
         {"table": [[200, 200], [198, 200]], "alternative": "two-sided"}),
        ("opposite-tail near-tie crossing p=0.05 (0.0661 vs 0.0393)", True,
         {"table": [[72, 10], [67, 2]], "alternative": "two-sided"}),
        ("opposite-tail near-tie in small tail (0.0225 vs 0.0151)", True,
         {"table": [[47, 26], [19, 27]], "alternative": "two-sided"}),
        ("outside the 1e-4 relative tolerance", False,
         {"table": [[20, 20], [18, 20]], "alternative": "two-sided"}),
        ("observed count is exactly the mode", False,
         {"table": [[200, 200], [199, 200]], "alternative": "two-sided"}),
        ("same affected tail table, greater tail", False,
         {"table": [[72, 10], [67, 2]], "alternative": "greater"}),
        ("same affected tail table, less tail", False,
         {"table": [[72, 10], [67, 2]], "alternative": "less"}),
    ]


def expected(p):
    (a, b), (c, d) = p["table"]
    n1, n2 = a + b, c + d
    N = a + c
    if n1 == 0 or n2 == 0 or N == 0 or (b + d) == 0:
        return 1.0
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

    return min(1.0, numerator / math.comb(n1 + n2, N))


def observed(p):
    from scipy.stats import fisher_exact
    return float(fisher_exact(p["table"], alternative=p["alternative"])[1])
