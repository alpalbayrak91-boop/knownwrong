"""DataFrame.corr(method='kendall') mishandles ties in its Cython implementation."""


def cases():
    return [
        ("issue example, ties in x", True, {"x": [1, 2, 1], "y": [2, 1, 3]}),
        ("ties only in y", True, {"x": [1, 2, 3, 4], "y": [1, 2, 2, 0]}),
        ("ties in both columns", True, {"x": [1, 1, 2, 3], "y": [4, 2, 2, 1]}),
        ("no ties, mixed order", False, {"x": [1, 2, 3, 4], "y": [3, 1, 4, 2]}),
        ("no ties, one inversion", False, {"x": [1, 2, 3, 4], "y": [1, 3, 2, 4]}),
        ("no ties, two separated inversions", False, {"x": [1, 2, 3, 4], "y": [2, 1, 4, 3]}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"x": p["x"], "y": p["y"]}, dtype="float64")
    return float(df.corr(method="kendall").loc["x", "y"])


def expected(p):
    # pandas' established method="kendall" rule is Kendall's tau-b, also the
    # default of scipy.stats.kendalltau:
    #   tau_b = (C - D) / sqrt((n0 - n1) * (n0 - n2))
    # C and D count concordant and discordant pairs, n0 = n*(n-1)/2, and
    # n1/n2 subtract the pairs tied in x/y respectively.
    x, y = p["x"], p["y"]
    n = len(x)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            product = (x[i] - x[j]) * (y[i] - y[j])
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1

    def tied_pairs(values):
        total = 0
        for value in set(values):
            count = values.count(value)
            total += count * (count - 1) // 2
        return total

    n0 = n * (n - 1) // 2
    denominator = ((n0 - tied_pairs(x)) * (n0 - tied_pairs(y))) ** 0.5
    return (concordant - discordant) / denominator
