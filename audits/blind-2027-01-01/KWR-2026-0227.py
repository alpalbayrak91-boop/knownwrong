def applies(p):
    api = p.get('api', 'expr')
    if api == 'column':
        if len(p['prefixes']) != 1:
            return False
        for v, pref in zip(p['values'], p['prefixes']):
            if v is None or pref is None:
                continue
            if len(v.encode('utf-8')) > 12 and 0 <= len(pref.encode('utf-8')) <= 3 and v.startswith(pref):
                return True
        return False
    pref = p['prefix']
    if pref is None:
        return False
    if len(pref.encode('utf-8')) > 3:
        return False
    return any(v is not None and len(v.encode('utf-8')) > 12 and v.startswith(pref) for v in p['values'])


def workaround(p):
    import polars as pl
    api = p.get('api', 'expr')
    if api == 'series':
        pref = p['prefix']
        s = pl.Series('a', p['values'], dtype=pl.String)
        return (s.str.slice(0, len(pref)) == pref).to_list()
    if api == 'column':
        if len(p['prefixes']) != 1:
            return False
        df = pl.DataFrame({'a': p['values'], 'p': p['prefixes']}, schema={'a': pl.String, 'p': pl.String})
        return df.select((pl.col('a').str.slice(0, pl.col('p').str.len_chars()) == pl.col('p')).alias('a'))['a'].to_list()
    pref = p['prefix']
    df = pl.DataFrame({'a': p['values']}, schema={'a': pl.String})
    return df.select((pl.col('a').str.slice(0, len(pref)) == pref).alias('a'))['a'].to_list()
