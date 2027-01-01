def applies(p):
    if not p.get('sparse', False):
        return False
    pairs = p.get('pairs', [])
    if not pairs or len(pairs[0]) < 2:
        return False
    first_level = [x[0] for x in pairs]
    return first_level != sorted(first_level)


def workaround(p):
    import pandas as pd
    import xarray as xr

    pairs = [tuple(x) for x in p['pairs']]
    names = ['lev%d' % i for i in range(len(pairs[0]))]
    index = pd.MultiIndex.from_tuples(pairs, names=names)
    if p.get('api', 'da') == 'ds':
        df = pd.DataFrame({'v': p['values']}, index=index, dtype='float64').sort_index()
        arr = xr.Dataset.from_dataframe(df, sparse=p['sparse'])['v']
    else:
        s = pd.Series(p['values'], index=index, dtype='float64').sort_index()
        arr = xr.DataArray.from_series(s, sparse=p['sparse'])
    totals = []
    for i in range(len(arr.coords[names[0]])):
        v = arr.isel({names[0]: i}).sum().data
        v = v.todense() if hasattr(v, 'todense') else v
        totals.append(float(v.item() if hasattr(v, 'item') else v))
    return totals
