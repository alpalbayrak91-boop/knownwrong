def applies(p):
    if p.get('container') == 'dataframe':
        return False
    if p.get('slice_pushdown') is False:
        return False
    if p.get('extra') in ('max', 'col'):
        return False
    n = len(p['a'])
    kind = p['slice']
    if kind in ('first', 'last'):
        eff = 1 if n >= 1 else 0
    elif kind in ('head', 'tail'):
        eff = min(max(p['k'], 0), n)
    elif kind == 'slice':
        offset = p.get('offset', 0)
        k = p['k']
        start = offset if offset >= 0 else n + offset
        end = start + k
        eff = max(0, min(end, n) - max(start, 0))
    else:
        return False
    return 0 < eff < n


def workaround(p):
    import polars as pl
    df = pl.DataFrame({'a': p['a']})
    col = pl.col('a')
    kind = p['slice']
    s = col.first() if kind == 'first' else col.last() if kind == 'last' else col.head(p['k']) if kind == 'head' else col.tail(p['k']) if kind == 'tail' else col.slice(p.get('offset', 0), p['k']) if kind == 'slice' else col.max()
    exprs = {'s': s}
    extra = p.get('extra')
    if extra == 'max':
        exprs['m'] = col.max()
    elif extra == 'col':
        exprs['c'] = col
    elif extra == 'lit':
        exprs['lit'] = pl.lit(99)
    len_op = p.get('len_op', 'len')
    exprs['n'] = pl.len().cast(pl.Int64) if len_op == 'cast' else pl.count() if len_op == 'count' else pl.len()
    if p.get('container') == 'dataframe':
        out = df.select(**exprs).to_dicts()[0]
    else:
        kw = {'engine': p.get('engine', 'in-memory'), 'optimizations': pl.QueryOptFlags(slice_pushdown=False)}
        out = df.lazy().select(**exprs).collect(**kw).to_dicts()[0]
    return {'s': out['s'], 'n': int(out['n'])}
