

def _out_of_support(z, k):
    if k > 0.0:
        return z < -2.0 / k
    if k < 0.0:
        return z > -2.0 / k
    return False


def applies(p):
    f = p['func']
    k = float(p['skew'])
    loc = float(p.get('loc', 0.0))
    scale = float(p.get('scale', 1.0))

    if f in ('cdf', 'sf', 'logcdf', 'logsf'):
        if k <= -0.000016:
            return True
        z = (float(p['x']) - loc) / scale
        return _out_of_support(z, k)

    if f == 'logpdf':
        z = (float(p['x']) - loc) / scale
        return _out_of_support(z, k)

    if f == 'pdf':
        z = (float(p['x']) - loc) / scale
        return abs(k) == 2.0 and _out_of_support(z, k)

    if f == 'entropy':
        return abs(k) == 2.0

    if f == 'expect':
        return abs(k) == 2.0

    if f == 'expect_window':
        if k <= -0.000016:
            return True
        if k >= 0.000016:
            lb = loc + scale * float(p['lo'])
            if lb < loc - 2.0 * scale / k:
                return True
        return abs(k) == 2.0

    raise ValueError(f)


def workaround(p):
    import math as _math
    from scipy.stats import pearson3

    f = p['func']
    k = float(p['skew'])
    loc = float(p.get('loc', 0.0))
    scale = float(p.get('scale', 1.0))

    if f in ('cdf', 'sf', 'logcdf', 'logsf', 'pdf', 'logpdf'):
        z = (float(p['x']) - loc) / scale
        outside = (k > 0.0 and z < -2.0 / k) or (k < 0.0 and z > -2.0 / k)
        if outside:
            if f == 'pdf':
                return 0.0
            if f == 'logpdf':
                return float('-inf')
            if f == 'cdf':
                return 0.0 if k > 0.0 else 1.0
            if f == 'logcdf':
                return float('-inf') if k > 0.0 else 0.0
            if f == 'sf':
                return 1.0 if k > 0.0 else 0.0
            return 0.0 if k > 0.0 else float('-inf')

        if f == 'pdf':
            return float(pearson3.pdf(z, k) / scale)
        if f == 'logpdf':
            return float(pearson3.logpdf(z, k) - _math.log(scale))

        if k <= -0.000016:
            swap = {'cdf': 'sf', 'sf': 'cdf', 'logcdf': 'logsf', 'logsf': 'logcdf'}
            return float(getattr(pearson3, swap[f])(-z, -k))
        return float(getattr(pearson3, f)(z, k))

    ks = _math.copysign(2.0 - 1e-9, k) if abs(k) == 2.0 else k

    if f == 'entropy':
        return [float(pearson3.entropy(ks, loc=loc, scale=scale)), 0.0001]

    if f == 'expect':
        return [float(pearson3.expect(lambda x: x * x, args=(ks,), loc=loc, scale=scale)), 0.0001]

    if f == 'expect_window':
        lo = float(p['lo'])
        hi = float(p['hi'])
        if ks < 0.0:
            rk = -ks
            rlo = max(-hi, -2.0 / rk + 1e-12)
            rhi = -lo
            val = pearson3.expect(lambda z: loc - scale * z, args=(rk,), lb=rlo, ub=rhi, conditional=True)
        else:
            if ks > 0.0:
                lo = max(lo, -2.0 / ks + 1e-12)
            val = pearson3.expect(lambda z: loc + scale * z, args=(ks,), lb=lo, ub=hi, conditional=True)
        return [float(val), 0.0001]

    raise ValueError(f)
