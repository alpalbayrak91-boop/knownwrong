"""np.cov(rowvar=False) mishandles a 2-D input with one row and several columns."""


def cases():
    return [
        ("three variables, one observation", True,
         {"data": [[1.0, 2.0, 3.0]], "rowvar": False, "ddof": 0}),
        ("constant values still require a matrix", True,
         {"data": [[1.0, 1.0]], "rowvar": False, "ddof": 0}),
        ("four variables, one observation", True,
         {"data": [[0.0, 1.0, 2.0, 3.0]], "rowvar": False, "ddof": 0}),
        ("two observations of three variables", False,
         {"data": [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]],
          "rowvar": False, "ddof": 0}),
        ("equivalent single observation with rowvar=True", False,
         {"data": [[1.0], [2.0], [3.0]], "rowvar": True, "ddof": 0}),
        ("one observation of only one variable", False,
         {"data": [[7.0]], "rowvar": False, "ddof": 0}),
    ]


def observed(p):
    import numpy as np
    result = np.cov(
        np.array(p["data"], dtype=float),
        rowvar=p["rowvar"],
        ddof=p["ddof"],
    )
    return result.tolist()


def expected(p):
    # The documentation says that with rowvar=False, "each column represents
    # a variable, while the rows contain observations"; with rowvar=True,
    # rows are variables. Covariance is the normalized sum of products of
    # deviations from the variable means, with divisor n_obs - ddof.
    # Thus one observation with ddof=0 gives an all-zero covariance matrix.
    if p["rowvar"]:
        variables = [list(row) for row in p["data"]]
    else:
        variables = [
            [row[j] for row in p["data"]]
            for j in range(len(p["data"][0]))
        ]

    n_obs = len(variables[0])
    means = [sum(values) / n_obs for values in variables]
    divisor = n_obs - p["ddof"]
    covariance = []
    for i, xi in enumerate(variables):
        row = []
        for j, xj in enumerate(variables):
            total = sum(
                (a - means[i]) * (b - means[j])
                for a, b in zip(xi, xj)
            )
            row.append(total / divisor)
        covariance.append(row)

    # np.cov squeezes the result to a scalar when there is only one variable.
    return covariance[0][0] if len(variables) == 1 else covariance
