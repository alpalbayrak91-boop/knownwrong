"""polars.spearman_rank_corr used null rows as ranked observations."""
import math


def cases():
    return [
        ("aligned nulls, three rows", True,
         {"a": [None, 1, 2], "b": [None, 2, 1]}),
        ("aligned nulls, four rows", True,
         {"a": [None, 1, 2, 3], "b": [None, 6, 4, 2]}),
        ("null in only one column", True,
         {"a": [None, 1, 2, 3], "b": [2, 4, 3, 1]}),
        ("zero is an observation, not a null", False,
         {"a": [0, 1, 2], "b": [0, 2, 1]}),
        ("four rows without missing values", False,
         {"a": [0, 1, 2, 3], "b": [0, 6, 4, 2]}),
        ("nonmonotone four-row example without nulls", False,
         {"a": [0, 1, 2, 3], "b": [2, 4, 3, 1]}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"a": p["a"], "b": p["b"]})
    result = df.select(pl.spearman_rank_corr("a", "b"))
    return float(result.to_series().to_list()[0])


def average_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        # One-based ranks i+1 through j share their mean when values tie.
        rank = (i + j + 1) / 2.0
        for k in range(i, j):
            result[order[k]] = rank
        i = j
    return result


def expected(p):
    # Documented rule: "null values are dropped". Spearman's coefficient is
    # Pearson's coefficient applied to ranks, so use pairwise-complete rows
    # first, then calculate average ranks and their Pearson correlation.
    pairs = [(x, y) for x, y in zip(p["a"], p["b"])
             if x is not None and y is not None]
    rx = average_ranks([x for x, y in pairs])
    ry = average_ranks([y for x, y in pairs])
    n = len(pairs)
    mx = math.fsum(rx) / n
    my = math.fsum(ry) / n
    covariance = math.fsum((x - mx) * (y - my) for x, y in zip(rx, ry))
    vx = math.fsum((x - mx) ** 2 for x in rx)
    vy = math.fsum((y - my) ** 2 for y in ry)
    return covariance / math.sqrt(vx * vy)
