"""scipy.stats.pearsonr uses the wrong tail for one-sided p-values when r < 0."""
import math


def cases():
    return [
        ("negative r=-0.5, less", True,
         {"x": [0, 1, 2], "y": [2, 0, 1], "alt": "less"}),
        ("negative r=-0.5, greater", True,
         {"x": [0, 1, 2], "y": [2, 0, 1], "alt": "greater"}),
        ("negative r=-sqrt(3)/2, less", True,
         {"x": [0, 1, 2], "y": [2, 0, 0], "alt": "less"}),
        ("negative r=-sqrt(3)/2, greater", True,
         {"x": [0, 1, 2], "y": [2, 0, 0], "alt": "greater"}),
        ("positive r=0.5, less", False,
         {"x": [0, 1, 2], "y": [1, 0, 2], "alt": "less"}),
        ("positive r=0.5, greater", False,
         {"x": [0, 1, 2], "y": [1, 0, 2], "alt": "greater"}),
        ("negative r, two-sided", False,
         {"x": [0, 1, 2], "y": [2, 0, 1], "alt": "two-sided"}),
    ]


def observed(p):
    from scipy.stats import pearsonr
    result = pearsonr(p["x"], p["y"], alternative=p["alt"])
    return float(result.pvalue)


def expected(p):
    # The documented Pearson test uses t = r*sqrt((n-2)/(1-r**2)), with
    # Student's t distribution on n-2 degrees of freedom: 'less' is P(T <= t),
    # 'greater' is P(T >= t), and 'two-sided' is twice the smaller tail.
    # Every case has n=3, hence df=1; the t CDF is then the Cauchy CDF,
    # F(t) = 1/2 + atan(t)/pi.
    x, y = p["x"], p["y"]
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    r = sxy / math.sqrt(sxx * syy)
    t = r * math.sqrt((n - 2) / (1 - r * r))
    cdf = 0.5 + math.atan(t) / math.pi

    if p["alt"] == "less":
        return cdf
    if p["alt"] == "greater":
        return 1.0 - cdf
    return 2.0 * min(cdf, 1.0 - cdf)
