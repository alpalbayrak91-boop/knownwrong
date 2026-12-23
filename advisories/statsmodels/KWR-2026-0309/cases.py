"""coint_johansen used y_t instead of lagged y_{t-1} when k_ar_diff=0."""
import math


def _data(variant):
    # Deterministic, stationary bivariate series with different frequencies.
    # Recursions keep the levels and differences on comparable, well-conditioned scales.
    rows = []
    x = 0.0
    y = 0.0
    for t in range(42 + 2 * variant):
        x = (0.35 * x
             + math.sin((1.11 + 0.13 * variant) * t + 0.4 * variant)
             + 0.27 * math.cos(0.43 * t + 0.2))
        y = (-0.22 * y + 0.41 * x
             + math.cos((0.87 + 0.07 * variant) * t + 0.6)
             - 0.23 * math.sin(0.31 * t + variant))
        rows.append([x, y])
    return rows


def cases():
    result = []
    # Trigger: k_ar_diff=0, for each det_order (-1, 0, 1).
    for variant in range(3):
        result.append((
            "k_ar_diff=0, det_order=-1, series %d" % variant,
            True,
            {"data": _data(variant), "k_ar_diff": 0, "det_order": -1},
        ))
    result.append((
        "k_ar_diff=0, det_order=0, series 0",
        True,
        {"data": _data(0), "k_ar_diff": 0, "det_order": 0},
    ))
    result.append((
        "k_ar_diff=0, det_order=1, series 0",
        True,
        {"data": _data(0), "k_ar_diff": 0, "det_order": 1},
    ))
    # Near misses: changing only k_ar_diff to 1 avoids the defective regressor.
    for variant in range(3):
        result.append((
            "k_ar_diff=1, det_order=-1, series %d" % variant,
            False,
            {"data": _data(variant), "k_ar_diff": 1, "det_order": -1},
        ))
    return result


def _mm(a, b):
    return [
        [sum(a[i][m] * b[m][j] for m in range(len(b)))
         for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def _cross(a, b):
    return [
        [sum(a[r][i] * b[r][j] for r in range(len(a)))
         for j in range(len(b[0]))]
        for i in range(len(a[0]))
    ]


def _inv2(a):
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    return [[a[1][1] / det, -a[0][1] / det],
            [-a[1][0] / det, a[0][0] / det]]


def _residualize(y, z):
    # Least-squares residuals of y on z (z already includes any deterministic terms).
    beta = _mm(_inv2(_cross(z, z)), _cross(z, y))
    fitted = _mm(z, beta)
    return [[y[r][j] - fitted[r][j] for j in range(2)]
            for r in range(len(y))]


def _trace(data, k_ar_diff, det_order):
    # Observation t uses dy_t, lagged differences through dy_{t-k_ar_diff},
    # and the lagged levels y_{t-1}.
    times = range(k_ar_diff + 1, len(data))
    dy = [[data[t][j] - data[t - 1][j] for j in range(2)] for t in times]
    levels = [[data[t - 1][j] for j in range(2)] for t in times]

    if k_ar_diff == 0:
        r0, r1 = dy, levels
    else:
        # All near misses have k_ar_diff=1, so the regressor is dy_{t-1}.
        z = [[data[t - 1][j] - data[t - 2][j] for j in range(2)]
             for t in times]
        r0 = _residualize(dy, z)
        r1 = _residualize(levels, z)

    if det_order == 0:
        # Constant term: demean the residuals (equivalent to including an intercept).
        for r in (r0, r1):
            n = len(r)
            mean = [sum(row[j] for row in r) / n for j in range(2)]
            for row in r:
                row[0] -= mean[0]
                row[1] -= mean[1]
    elif det_order == 1:
        # Linear trend: regress the residuals on [1, t] and keep the residuals.
        z = [[1.0, float(i)] for i in range(len(r0))]
        r0 = _residualize(r0, z)
        r1 = _residualize(r1, z)

    s00 = _cross(r0, r0)
    s11 = _cross(r1, r1)
    s10 = _cross(r1, r0)
    s01 = _cross(r0, r1)
    matrix = _mm(_inv2(s11), _mm(s10, _mm(_inv2(s00), s01)))

    # The two eigenvalues of this 2x2 matrix are real canonical correlations.
    trace = matrix[0][0] + matrix[1][1]
    det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    root = math.sqrt(max(0.0, trace * trace - 4.0 * det))
    eigenvalues = [(trace + root) / 2.0, (trace - root) / 2.0]
    return -len(dy) * sum(math.log1p(-value) for value in eigenvalues)


def observed(p):
    import numpy as np
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    data = np.asarray(p["data"], dtype=float)
    result = coint_johansen(data, p["det_order"], p["k_ar_diff"])
    return float(result.lr1[0])


def expected(p):
    # Johansen's rule uses "the lagged levels y_{t-1}", not y_t. If R0 and R1
    # are the residuals of the differences and those levels on the lagged
    # differences (and on the deterministic terms for det_order 0 or 1), the
    # rank-zero trace statistic is -n * sum(log(1-lambda_i)), with lambda_i the
    # eigenvalues of inv(S11) @ S10 @ inv(S00) @ S01. Dividing the moment
    # matrices by n is unnecessary because those factors cancel from the
    # eigenvalues.
    return _trace(p["data"], p["k_ar_diff"], p["det_order"])
