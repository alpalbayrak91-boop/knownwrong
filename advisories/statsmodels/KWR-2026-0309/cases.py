"""coint_johansen used y_t instead of lagged y_{t-1} when k_ar_diff=0."""
import math


def _data(variant):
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
    for variant in range(3):
        result.append((
            "k_ar_diff=1, det_order=-1, series %d" % variant,
            False,
            {"data": _data(variant), "k_ar_diff": 1, "det_order": -1},
        ))
    result.append((
        "k_ar_diff=1, det_order=0, series 0",
        False,
        {"data": _data(0), "k_ar_diff": 1, "det_order": 0},
    ))
    result.append((
        "k_ar_diff=1, det_order=1, series 0",
        False,
        {"data": _data(0), "k_ar_diff": 1, "det_order": 1},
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


def _solve(mat, rhs):
    # Gaussian elimination with partial pivoting for k x k linear system.
    k = len(mat)
    m = len(rhs[0])
    a = [row[:] for row in mat]
    b = [row[:] for row in rhs]
    for i in range(k):
        pivot = max(range(i, k), key=lambda r: abs(a[r][i]))
        a[i], a[pivot] = a[pivot], a[i]
        b[i], b[pivot] = b[pivot], b[i]
        diag = a[i][i]
        for r in range(i + 1, k):
            factor = a[r][i] / diag
            for c in range(i, k):
                a[r][c] -= factor * a[i][c]
            for j in range(m):
                b[r][j] -= factor * b[i][j]
    sol = [[0.0] * m for _ in range(k)]
    for i in range(k - 1, -1, -1):
        for j in range(m):
            sol[i][j] = (b[i][j] - sum(a[i][c] * sol[c][j] for c in range(i + 1, k))) / a[i][i]
    return sol


def _residualize(y, z):
    beta = _solve(_cross(z, z), _cross(z, y))
    fitted = _mm(z, beta)
    return [[y[r][j] - fitted[r][j] for j in range(len(y[0]))]
            for r in range(len(y))]


def _detrend(y, order):
    if order == -1:
        return [list(row) for row in y]
    n = len(y)
    if order == 0:
        mean = [sum(row[j] for row in y) / n for j in range(len(y[0]))]
        return [[row[j] - mean[j] for j in range(len(y[0]))] for row in y]
    if order == 1:
        z = [[1.0, float(i)] for i in range(n)]
        return _residualize(y, z)
    raise ValueError(order)


def _trace(data, k_ar_diff, det_order):
    # Matches statsmodels coint_johansen's documented detrending and lag structure
    # with the corrected lagged levels lx = endog[k_ar_diff:-1] and all k_ar_diff lags.
    f = 0 if det_order >= 0 else -1
    endog = _detrend(data, det_order)
    dx_full = [[endog[t][j] - endog[t - 1][j] for j in range(2)]
               for t in range(1, len(endog))]
    dx = _detrend(dx_full[k_ar_diff:], f)
    lx = _detrend(endog[k_ar_diff:-1], f)

    if k_ar_diff == 0:
        r0, r1 = dx, lx
    else:
        t_len = len(dx)
        z_cols = []
        for lag in range(1, k_ar_diff + 1):
            start = k_ar_diff - lag
            lag_block = _detrend(dx_full[start : start + t_len], f)
            z_cols.append(lag_block)
        z = [[val for block in z_cols for val in block[r]] for r in range(t_len)]
        r0 = _residualize(dx, z)
        r1 = _residualize(lx, z)

    s00 = _cross(r0, r0)
    s11 = _cross(r1, r1)
    s10 = _cross(r1, r0)
    s01 = _cross(r0, r1)
    matrix = _mm(_inv2(s11), _mm(s10, _mm(_inv2(s00), s01)))

    trace = matrix[0][0] + matrix[1][1]
    det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    root = math.sqrt(max(0.0, trace * trace - 4.0 * det))
    eigenvalues = [(trace + root) / 2.0, (trace - root) / 2.0]
    return -len(dx) * sum(math.log1p(-value) for value in eigenvalues)


def observed(p):
    import numpy as np
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    data = np.asarray(p["data"], dtype=float)
    result = coint_johansen(data, p["det_order"], p["k_ar_diff"])
    return float(result.lr1[0])


def expected(p):
    return _trace(p["data"], p["k_ar_diff"], p["det_order"])


def same(a, b):
    # Allow tiny floating-point roundoff from QR/eigenvalue decompositions.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
