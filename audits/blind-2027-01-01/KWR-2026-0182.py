import math


def applies(p):
    interp = p['interpolation']
    if interp is not None and interp != 'nearest':
        return False
    vals = p['values']
    w = p['window']
    min_s = p['min_samples']
    q = p['q']
    for i in range(len(vals)):
        win = [v for v in vals[max(0, i - w + 1):i + 1] if v is not None and not (isinstance(v, float) and math.isnan(v))]
        m = len(win)
        if m < min_s or m < 2:
            continue
        sw = sorted(win)
        if sw[0] == sw[-1]:
            continue
        idx_bug = min(math.floor(q * m), m - 1)
        idx_true = min(math.floor(q * (m - 1) + 0.5), m - 1)
        if idx_bug != idx_true and sw[idx_bug] != sw[idx_true]:
            return True
    return False


def workaround(p):
    import polars as pl
    df = pl.DataFrame({'v': p['values']}, schema={'v': pl.Float64})
    w = p['window']
    min_s = p['min_samples']
    q = p['q']
    interp = 'nearest' if p['interpolation'] is None else p['interpolation']
    out = (
        df.with_row_index('i')
        .rolling('i', period=f'{w}i')
        .agg(pl.col('v').drop_nulls().alias('w'))
        .select(
            pl.when(pl.col('w').list.len() >= min_s)
            .then(pl.col('w').list.eval(pl.element().quantile(q, interpolation=interp)).list.first())
            .alias('q')
        )['q']
    )
    return [None if v is None else float(v) for v in out.to_list()]
