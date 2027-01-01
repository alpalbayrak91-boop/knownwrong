import math


def applies(p):
    count1, n1, count2, n2 = p['count1'], p['n1'], p['count2'], p['n2']
    low, upp = p['low'], p['upp']
    if p['fn'] == 'poisson':
        r1, r2 = count1 / n1, count2 / n2

        def z(m):
            if p['method'] == 'score':
                r2h = (count1 + count2) / (m * n1 + n2)
                v = m * r2h / n1 + m * m * r2h / n2
            else:
                v = r1 / n1 + m * m * r2 / n2
            return (r1 - m * r2) / math.sqrt(v)

        return abs(z(low) + z(upp)) > 1e-6
    p1, p2 = count1 / n1, count2 / n2
    return abs((low + upp) - 2.0 * (p1 - p2)) > 1e-6


def workaround(p):
    from statsmodels.stats.proportion import tost_proportions_2indep
    from statsmodels.stats.rates import tost_poisson_2indep
    if p['fn'] == 'poisson':
        res = tost_poisson_2indep(p['count1'], p['n1'], p['count2'], p['n2'], p['low'], p['upp'], method=p['method'])
    else:
        res = tost_proportions_2indep(p['count1'], p['n1'], p['count2'], p['n2'], p['low'], p['upp'], method=p['method'], compare='diff')
    return float(max(res.results_larger.pvalue, res.results_smaller.pvalue))
