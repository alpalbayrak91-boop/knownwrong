"""scipy.stats.spearmanr collapses a multi-variable result when an early column is constant."""
import math


def cases():
    original = [[0.0, 0.0, float(i), -float(i)] for i in range(10)]
    first_constant = [[1.0, float(i), float(i * i)] for i in range(6)]
    second_constant = [[float(i), 2.0, -float(i)] for i in range(5)]

    # Near misses: neither early column is constant, or there are only two variables.
    no_constant = [
        [0.0, 0.0, 4.0],
        [1.0, 1.0, 3.0],
        [2.0, 3.0, 2.0],
        [3.0, 2.0, 1.0],
        [4.0, 4.0, 0.0],
    ]
    later_constant = [
        [float(i), -float(i), 3.0, float(i * i)] for i in range(6)
    ]
    two_columns = [[7.0, float(i)] for i in range(6)]

    return [
        ("both first columns constant, later columns vary", True, {"data": original}),
        ("only first column constant", True, {"data": first_constant}),
        ("only second column constant", True, {"data": second_constant}),
        ("no constant column and nontrivial ranks", False, {"data": no_constant}),
        ("only a later column constant", False, {"data": later_constant}),
        ("constant column with only two variables", False, {"data": two_columns}),
    ]


def observed(p):
    from scipy.stats import spearmanr
    statistic = spearmanr(p["data"]).statistic
    # This normalizes both the erroneous scalar and the correct matrix without
    # indexing either one; NumPy scalars and arrays both provide tolist().
    return statistic.tolist() if hasattr(statistic, "tolist") else float(statistic)


def expected(p):
    # Spearman's rho is the Pearson correlation of average ranks. A constant
    # column has zero variance after ranking, so every coefficient involving it
    # is undefined (NaN), while coefficients among other columns remain defined.
    rows = p["data"]
    columns = [[row[j] for row in rows] for j in range(len(rows[0]))]

    def average_ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        start = 0
        while start < len(order):
            stop = start
            while (stop + 1 < len(order)
                   and values[order[stop + 1]] == values[order[start]]):
                stop += 1
            rank = (start + stop) / 2.0 + 1.0
            for k in range(start, stop + 1):
                ranks[order[k]] = rank
            start = stop + 1
        return ranks

    constant = [len(set(column)) == 1 for column in columns]
    ranked = [average_ranks(column) for column in columns]

    def rho(i, j):
        if constant[i] or constant[j]:
            return float("nan")
        x, y = ranked[i], ranked[j]
        mean_x = sum(x) / len(x)
        mean_y = sum(y) / len(y)
        numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
        denominator = math.sqrt(
            sum((a - mean_x) ** 2 for a in x)
            * sum((b - mean_y) ** 2 for b in y)
        )
        return numerator / denominator

    # The public API returns the off-diagonal coefficient as a scalar for two
    # variables, and the full correlation matrix for more than two variables.
    if len(columns) == 2:
        return rho(0, 1)
    return [[rho(i, j) for j in range(len(columns))]
            for i in range(len(columns))]
