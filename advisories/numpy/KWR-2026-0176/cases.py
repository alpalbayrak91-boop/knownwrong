"""np.cov and np.corrcoef with rowvar=False skip the transpose for 2-D inputs of shape (1, n_variables)."""

import math
import struct


def _to_f32(v):
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def cases():
    return [
        ("cov, three variables, one observation, ddof=0", True,
         {"fn": "cov", "data": [[1.0, 2.0, 3.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": 0}),
        ("cov, default ddof=None, one observation", True,
         {"fn": "cov", "data": [[1.0, 2.0, 3.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": None}),
        ("cov, bias=True, one observation", True,
         {"fn": "cov", "data": [[1.0, 2.0, 3.0]], "dtype": "float64", "rowvar": False, "bias": True, "ddof": None}),
        ("cov, constant values, ddof=0", True,
         {"fn": "cov", "data": [[5.0, 5.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": 0}),
        ("corrcoef, three variables, one observation", True,
         {"fn": "corrcoef", "data": [[1.0, 2.0, 3.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": None}),
        ("cov, two observations of three variables", False,
         {"fn": "cov", "data": [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": 0}),
        ("cov, equivalent single observation with rowvar=True", False,
         {"fn": "cov", "data": [[1.0], [2.0], [3.0]], "dtype": "float64", "rowvar": True, "bias": False, "ddof": 0}),
        ("cov, one observation of one variable", False,
         {"fn": "cov", "data": [[7.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": 0}),
        ("cov, 1-D input with rowvar=False", False,
         {"fn": "cov", "data": [1.0, 2.0, 3.0], "dtype": "float64", "rowvar": False, "bias": False, "ddof": 0}),
        ("corrcoef, two observations of three variables", False,
         {"fn": "corrcoef", "data": [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]], "dtype": "float64", "rowvar": False, "bias": False, "ddof": None}),
    ]


def observed(p):
    import numpy as np

    x = np.array(p["data"], dtype=p["dtype"])
    if p["fn"] == "corrcoef":
        return np.corrcoef(x, rowvar=p["rowvar"]).tolist()
    kwargs = {"rowvar": p["rowvar"], "bias": p["bias"]}
    if p["ddof"] is not None:
        kwargs["ddof"] = p["ddof"]
    return np.cov(x, **kwargs).tolist()


def expected(p):
    data = p["data"]
    conv = _to_f32 if p["dtype"] == "float32" else float
    if data and not isinstance(data[0], list):
        variables = [[conv(v) for v in data]]
    elif p["rowvar"]:
        variables = [[conv(v) for v in row] for row in data]
    else:
        variables = [[conv(row[j]) for row in data] for j in range(len(data[0]))]

    n_vars = len(variables)
    n_obs = len(variables[0])
    means = [sum(vals) / n_obs for vals in variables]
    if p["fn"] == "corrcoef":
        ddof = 1
    elif p["ddof"] is not None:
        ddof = p["ddof"]
    else:
        ddof = 0 if p["bias"] else 1
    divisor = n_obs - ddof

    cov = []
    for i, xi in enumerate(variables):
        row = []
        for j, xj in enumerate(variables):
            total = sum((a - means[i]) * (b - means[j]) for a, b in zip(xi, xj))
            if divisor <= 0:
                if abs(total) <= 1e-15:
                    row.append(float("nan"))
                else:
                    row.append(float("inf") if total > 0 else float("-inf"))
            else:
                row.append(total / divisor)
        cov.append(row)

    if p["fn"] == "corrcoef":
        corr = []
        for i in range(n_vars):
            row = []
            for j in range(n_vars):
                di, dj = cov[i][i], cov[j][j]
                if math.isnan(di) or math.isnan(dj) or math.isinf(di) or math.isinf(dj) or di <= 0.0 or dj <= 0.0:
                    row.append(float("nan"))
                else:
                    row.append(cov[i][j] / math.sqrt(di * dj))
            corr.append(row)
        return corr[0][0] if n_vars == 1 else corr

    return cov[0][0] if n_vars == 1 else cov


def same(a, b):
    # np.cov and np.corrcoef upcast float32 inputs to float64 internally, so 1e-9 is tight.
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b
