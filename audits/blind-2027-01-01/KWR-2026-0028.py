def applies(p):
    levels = p.get('levels', [])
    codes = p.get('codes', [])
    if len(levels) < 2:
        return False
    for lev, cds in zip(levels, codes):
        used_order = []
        seen = set()
        for c in cds:
            if c >= 0 and c not in seen:
                seen.add(c)
                used_order.append(c)
        if len(seen) == len(lev):
            if list(lev) != sorted(lev):
                return True
        else:
            used_labels = [lev[c] for c in used_order]
            if used_labels != sorted(used_labels):
                return True
    return False


def workaround(p):
    import pandas as pd
    import xarray as xr

    api = p.get('api', 'df.to_xarray')
    names = ['lev%d' % i for i in range(len(p['levels']))]
    raw_index = pd.MultiIndex(levels=p['levels'], codes=p['codes'], names=names)
    index = pd.MultiIndex.from_tuples(raw_index.tolist(), names=raw_index.names)
    if api in ('s.to_xarray', 'da.from_series'):
        series = pd.Series([row[0] for row in p['values']], index=index)
        da = series.to_xarray() if api == 's.to_xarray' else xr.DataArray.from_series(series)
        return [None if val != val else int(val) for query in p['queries'] for val in [da.sel(dict(zip(names, query))).values.item()]]
    columns = ['C%d' % i for i in range(len(p['values'][0]))]
    frame = pd.DataFrame(p['values'], index=index, columns=columns)
    dataset = frame.to_xarray() if api == 'df.to_xarray' else xr.Dataset.from_dataframe(frame)
    return [[None if val != val else int(val) for col in columns for val in [dataset[col].sel(dict(zip(names, query))).values.item()]] for query in p['queries']]
