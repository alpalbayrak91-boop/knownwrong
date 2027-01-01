def _matmul(x, y):
    return [
        [sum(x[i][k] * y[k][j] for k in range(len(y))) for j in range(len(y[0]))]
        for i in range(len(x))
    ]


def _eigh_residual(a, b, t, w, v):
    if t == 1:
        lhs = _matmul(a, v)
        rhs = _matmul(b, v)
    elif t == 2:
        lhs = _matmul(a, _matmul(b, v))
        rhs = v
    else:
        lhs = _matmul(b, _matmul(a, v))
        rhs = v
    return float(
        max(
            abs(lhs[i][j] - w[j] * rhs[i][j])
            for i in range(len(lhs))
            for j in range(len(lhs[0]))
        )
    )


def _eigvalsh_power_residual(a, b, t, w):
    n = len(a)
    m = _matmul(a, b)
    m2 = _matmul(m, m)
    tr1 = sum(m[i][i] for i in range(n)).real
    tr2 = sum(m2[i][i] for i in range(n)).real
    return float(
        max(abs(sum(w) - tr1), abs(sum(x * x for x in w) - tr2) / max(1.0, abs(tr2)))
    )


def applies(p):
    if p.get('b') is None or p.get('type', 1) not in (2, 3):
        return False
    a = p['a']
    b = p['b']
    ab = _matmul(a, b)
    return any(
        abs(ab[i][j] - a[i][j]) > 1e-12
        for i in range(len(a))
        for j in range(len(a[0]))
    )


def workaround(p):
    import numpy as np
    import scipy.linalg

    dtype = np.dtype(p.get('dtype', 'float64'))
    a = np.array(p['a'], dtype=dtype)
    b = np.array(p['b'], dtype=dtype)
    t = p['type']
    fn = p.get('fn', 'eigh')
    lower = p.get('lower', True)
    driver = p.get('driver')

    if t == 1:
        kw = {'type': t, 'lower': lower}
        if driver is not None:
            kw['driver'] = driver
        if fn == 'eigvalsh':
            w = scipy.linalg.eigvalsh(a, b, **kw).tolist()
            return _eigvalsh_power_residual(p['a'], p['b'], t, w)
        w, v = scipy.linalg.eigh(a, b, **kw)
        return _eigh_residual(p['a'], p['b'], t, w.tolist(), v.tolist())

    chol = scipy.linalg.cholesky(b, lower=True)
    chol_h = chol.T.conj()
    c = chol_h @ a @ chol
    std_kw = {'lower': lower}
    if driver is not None and driver not in ('gv', 'gvd', 'gvx'):
        std_kw['driver'] = driver

    if fn == 'eigvalsh':
        w = scipy.linalg.eigvalsh(c, **std_kw).tolist()
        return _eigvalsh_power_residual(p['a'], p['b'], t, w)

    w, y = scipy.linalg.eigh(c, **std_kw)
    if t == 2:
        v = scipy.linalg.solve_triangular(chol_h, y, lower=False)
    else:
        v = chol @ y
    return _eigh_residual(p['a'], p['b'], t, w.tolist(), v.tolist())
