import math


def applies(p):
    if abs(p['ratio'] - 1.0) <= 1e-12:
        return False
    diff = p['p1'] - p['p2']
    if p['fn'] == 'samplesize':
        if p['alternative'] != 'two-sided' and abs(p['alpha'] - 0.5) <= 1e-12:
            return False
        return True
    return abs(diff) > 1e-15


def workaround(p):
    from statsmodels.stats.power import normal_power_het, normal_sample_size_one_tail
    p1, p2, ratio, alpha, alt = p['p1'], p['p2'], p['ratio'], p['alpha'], p['alternative']
    diff = p1 - p2
    p_pool = (p1 + ratio * p2) / (1.0 + ratio)
    std_null = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 + 1.0 / ratio))
    std_alt = math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2) / ratio)
    if p['fn'] == 'samplesize':
        a = alpha / 2.0 if alt == 'two-sided' else alpha
        return float(normal_sample_size_one_tail(diff, p['power'], a, std_null=std_null, std_alternative=std_alt))
    return float(normal_power_het(diff, p['nobs1'], alpha, std_null=std_null, std_alternative=std_alt, alternative=alt))
