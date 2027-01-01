def applies(p):
    if p['alt'] not in ('less', 'greater'):
        return False
    x = [float(v) for v in p['x']]
    y = [float(v) for v in p['y']]
    n = len(x)
    if n < 3 or n != len(y):
        return False
    if len(set(x)) <= 1 or len(set(y)) <= 1:
        return False
    mx = sum(x) / n
    my = sum(y) / n
    cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    return cov < 0.0


def workaround(p):
    import numpy as np
    from scipy.stats import pearsonr

    alt = p['alt']
    dt = p.get('dtype')
    x = np.asarray(p['x'], dtype=dt) if dt else p['x']
    y = np.asarray(p['y'], dtype=dt) if dt else p['y']
    res = pearsonr(x, y, alternative='two-sided')
    r = float(res.statistic)
    p2 = float(res.pvalue)
    if alt == 'two-sided':
        return p2
    if len(p['x']) >= 3:
        if (r < 0.0 and alt == 'less') or (r > 0.0 and alt == 'greater'):
            return p2 / 2.0
        return 1.0 - p2 / 2.0
    return float(pearsonr(x, y, alternative=alt).pvalue)
