import math


def _make_data(p):
    import numpy as np
    import pandas as pd
    raw = [float('nan') if v is None else float(v) for v in p['data']]
    c = p['container']
    return np.array(raw, dtype=float) if c == 'array' else pd.Series(raw, dtype=float) if c == 'series' else pd.DataFrame({'x': raw}, dtype=float) if c == 'dataframe' else raw


def _extract(frame, stats):
    col = frame.columns[0]
    keys = ['mean', 'std_err', 'upper_ci', 'lower_ci', 'std', 'median']
    if stats is not None:
        want = []
        for s in stats:
            if s == 'ci':
                want.extend(['upper_ci', 'lower_ci'])
            elif s in keys:
                want.append(s)
        keys = want
    return {k: float(frame.loc[k, col]) for k in keys if k in frame.index}


def applies(p):
    vals = [float(v) for v in p['data'] if v is not None and not math.isnan(float(v))]
    if len(vals) < 2:
        return False
    if all(v == vals[0] for v in vals):
        return False
    stats = p['stats']
    if stats is not None and 'std_err' not in stats and 'ci' not in stats:
        return False
    return True


def workaround(p):
    from scipy import stats as sp_stats
    from statsmodels.stats.descriptivestats import Description, describe
    data = _make_data(p)
    stats, alpha, use_t = p['stats'], p.get('alpha', 0.05), p.get('use_t', False)
    want_stats = None
    if stats is not None:
        want_stats = list(stats)
        for req in ('nobs', 'missing', 'mean', 'std'):
            if req not in want_stats:
                want_stats.append(req)
    frame = Description(data, want_stats, alpha=alpha, use_t=use_t).frame if p['fn'] == 'Description' else describe(data, want_stats, alpha=alpha, use_t=use_t)
    out = _extract(frame, stats)
    col = frame.columns[0]
    count = float(frame.loc['nobs', col]) - float(frame.loc['missing', col])
    if count > 0 and 'std' in frame.index:
        std_err = float(frame.loc['std', col]) / math.sqrt(count)
        if 'std_err' in out:
            out['std_err'] = std_err
        if ('upper_ci' in out or 'lower_ci' in out) and 'mean' in frame.index:
            mean = float(frame.loc['mean', col])
            q = float(sp_stats.t.ppf(1.0 - alpha / 2.0, count - 1.0)) if (use_t and count > 1) else float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
            if 'upper_ci' in out:
                out['upper_ci'] = mean + q * std_err
            if 'lower_ci' in out:
                out['lower_ci'] = mean - q * std_err
    return out
