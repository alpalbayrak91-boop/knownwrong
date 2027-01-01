import math


def _is_nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def applies(p):
    if p['center'] != 'trimmed':
        return False
    cut = 0.05 if p['proportiontocut'] is None else float(p['proportiontocut'])
    drop_na = p.get('form') == 'nan'
    for s in p['samples']:
        n = sum(1 for v in s if not _is_nan(v)) if drop_na else len(s)
        if cut * n >= 1.0:
            return True
    return False


def workaround(p):
    import numpy as np
    from scipy import stats

    form = p.get('form', 'lists')
    cut = 0.05 if p['proportiontocut'] is None else float(p['proportiontocut'])
    if p['center'] != 'trimmed':
        fn = getattr(stats, p['func'])
        kw = {'center': p['center']}
        if p['proportiontocut'] is not None:
            kw['proportiontocut'] = p['proportiontocut']
        if form == 'lists':
            args = [list(s) for s in p['samples']]
        elif form == 'arrays':
            args = [np.array(s, dtype=float) for s in p['samples']]
        elif form == 'columns':
            args = [np.array(s, dtype=float).reshape(-1, 1) for s in p['samples']]
        else:
            args = [np.array([float('nan') if v is None else v for v in s]) for s in p['samples']]
            kw['nan_policy'] = 'omit'
        r = fn(*args, **kw)
        return [float(np.ravel(r[0])[0]), float(np.ravel(r[1])[0])]

    groups = []
    for s in p['samples']:
        if form == 'nan':
            arr = np.array([float('nan') if v is None else v for v in s], dtype=float)
            arr = arr[~np.isnan(arr)]
        else:
            arr = np.array(s, dtype=float)
        groups.append(arr)

    devs = [np.abs(g - stats.trim_mean(g, cut)) for g in groups]

    if p['func'] == 'levene':
        r = stats.f_oneway(*devs)
        return [float(r.statistic), float(r.pvalue)]

    all_devs = np.concatenate(devs)
    ranks = stats.rankdata(all_devs)
    total_n = len(all_devs)
    scores = stats.norm.ppf(ranks / (2.0 * (total_n + 1)) + 0.5)
    overall_mean = scores.mean()
    score_groups = []
    idx = 0
    for g in groups:
        score_groups.append(scores[idx : idx + len(g)])
        idx += len(g)
    stat = float(
        sum(len(sg) * (sg.mean() - overall_mean) ** 2 for sg in score_groups)
        / scores.var(ddof=1)
    )
    pval = float(stats.chi2.sf(stat, len(groups) - 1))
    return [stat, pval]
