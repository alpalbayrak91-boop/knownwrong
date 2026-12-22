"""describe computes std_err as std / n instead of std / sqrt(n)."""
import math


def cases():
    return [
        ("std_err, four integers", True,
         {"data": [0, 1, 2, 3], "stat": "std_err"}),
        ("std_err, five values", True,
         {"data": [2.0, 4.0, 4.0, 4.0, 5.0], "stat": "std_err"}),
        ("std_err, two values", True,
         {"data": [1.0, 3.0], "stat": "std_err"}),
        ("std itself is unaffected", False,
         {"data": [0, 1, 2, 3], "stat": "std"}),
        ("std_err with one observation is undefined", False,
         {"data": [7.0], "stat": "std_err"}),
        ("std_err of a constant sample is zero", False,
         {"data": [5.0, 5.0, 5.0, 5.0], "stat": "std_err"}),
    ]


def observed(p):
    from statsmodels.stats.descriptivestats import describe
    result = describe(p["data"], [p["stat"]])
    return float(result.loc[p["stat"], 0])


def expected(p):
    # "std" is the sample standard deviation (ddof=1), and "std_err" is the
    # standard error of the mean: std / sqrt(n), as in scipy.stats.sem.
    values = [float(value) for value in p["data"]]
    n = len(values)
    if n < 2:
        return float("nan")
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    std = math.sqrt(variance)
    if p["stat"] == "std":
        return std
    return std / math.sqrt(n)
