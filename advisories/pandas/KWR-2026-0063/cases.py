"""DataFrame.corr(method='kendall') mishandles ties and min_periods diagonals in its Cython path."""


def cases():
    return [
        ("issue example, ties in x", True,
         {"x": [1, 2, 1], "y": [2, 1, 3], "dtype": "float64", "min_periods": 1, "diag": False}),
        ("ties only in y, int64", True,
         {"x": [1, 2, 3, 4], "y": [1, 2, 2, 0], "dtype": "int64", "min_periods": 1, "diag": False}),
        ("ties in both columns with NaN keeping tie", True,
         {"x": [1, 1, 2, 3, 4], "y": [4, 2, 2, 1, None], "dtype": "float64", "min_periods": 1, "diag": False}),
        ("all tied in x returns 1/-1 instead of NaN", True,
         {"x": [1, 1, 1], "y": [1, 2, 3], "dtype": "float64", "min_periods": 1, "diag": False}),
        ("diagonal with valid count equal to min_periods", True,
         {"x": [1, 2, 3], "y": [2, 1, 3], "dtype": "float64", "min_periods": 3, "diag": True}),
        ("no ties, mixed order", False,
         {"x": [1, 2, 3, 4], "y": [3, 1, 4, 2], "dtype": "float64", "min_periods": 1, "diag": False}),
        ("NaN hides the only tie", False,
         {"x": [1, 1, 2, 3], "y": [4, None, 2, 1], "dtype": "float64", "min_periods": 1, "diag": False}),
        ("diagonal with valid count above min_periods", False,
         {"x": [1, 2, 3], "y": [2, 1, 3], "dtype": "float64", "min_periods": 2, "diag": True}),
        ("no ties, one inversion, float32", False,
         {"x": [1, 2, 3, 4], "y": [1, 3, 2, 4], "dtype": "float32", "min_periods": 1, "diag": False}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"x": p["x"], "y": p["y"]}, dtype=p["dtype"])
    corr = df.corr(method="kendall", min_periods=p["min_periods"])
    v = corr.loc["x", "x"] if p.get("diag") else corr.loc["x", "y"]
    return None if pd.isna(v) else float(v)


def expected(p):
    if p.get("diag"):
        valid = sum(1 for v in p["x"] if v is not None)
        return 1.0 if valid >= p["min_periods"] and valid >= 2 else None

    pairs = [(a, b) for a, b in zip(p["x"], p["y"]) if a is not None and b is not None]
    n = len(pairs)
    if n < max(2, p["min_periods"]):
        return None
    x = [a for a, _ in pairs]
    y = [b for _, b in pairs]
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
    denom_sq = (n0 - tied_pairs(x)) * (n0 - tied_pairs(y))
    if denom_sq == 0:
        return None
    return (concordant - discordant) / (denom_sq ** 0.5)
