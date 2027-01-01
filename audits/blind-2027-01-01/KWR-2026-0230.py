import math


def applies(p):
    if p['alternative'] != 'two-sided':
        return False
    table = p['table']
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    r1 = a + b
    r2 = c + d
    c1 = a + c
    c2 = b + d
    if r1 <= 0 or r2 <= 0 or c1 <= 0 or c2 <= 0:
        return False
    n = r1 + r2
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    mode = int((c1 + 1) * (r1 + 1) / (n + 2))
    w_obs = math.comb(r1, a) * math.comb(r2, c)
    w_mode = math.comb(r1, mode) * math.comb(r2, c1 - mode)
    total = math.comb(n, c1)
    weights = {k: math.comb(r1, k) * math.comb(r2, c1 - k) for k in range(lo, hi + 1)}
    true_p_lt_1 = sum(w for w in weights.values() if w <= w_obs) < total
    max_wm = max(w_mode, w_obs)
    if (max_wm - w_obs) * 10000 <= max_wm and true_p_lt_1:
        return True
    opp_keys = (k for k in range(lo, hi + 1) if (k >= mode if a < mode else k <= mode))
    for k in opp_keys:
        w_k = weights[k]
        if w_obs < w_k and 9999 * w_k <= 10000 * w_obs:
            return True
    return False


def workaround(p):
    from scipy.stats import fisher_exact, hypergeom

    if p['alternative'] != 'two-sided':
        return float(fisher_exact(p['table'], alternative=p['alternative'])[1])

    table = p['table']
    a, b = int(table[0][0]), int(table[0][1])
    c, d = int(table[1][0]), int(table[1][1])
    m = a + b + c + d
    n = a + c
    big_n = a + b
    lo = max(0, n - (c + d))
    hi = min(big_n, n)
    p_obs = float(hypergeom.pmf(a, m, n, big_n))
    cutoff = p_obs * (1.0 + 1e-12)
    total = sum(
        pmf
        for k in range(lo, hi + 1)
        for pmf in (float(hypergeom.pmf(k, m, n, big_n)),)
        if pmf <= cutoff
    )
    return float(min(1.0, total))
