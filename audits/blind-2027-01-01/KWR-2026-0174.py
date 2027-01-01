def applies(p):
    ranks = {'s': 0, 'ms': 1, 'us': 2, 'ns': 3}
    src_u = p.get('src_unit')
    tgt_u = p.get('tgt_unit')
    if src_u not in ranks or tgt_u not in ranks:
        return False
    if ranks[tgt_u] <= ranks[src_u]:
        return False
    max_h = 9 * p['src_step_h']
    return any(0 < h <= max_h for h in p.get('tgt_offsets_h', []))


def workaround(p):
    import numpy as np
    import pandas as pd
    import xarray as xr

    api, kind, method = p.get('api', 'da.interp'), p.get('kind', 'dt'), p.get('method', 'linear')
    if kind == 'td':
        src = pd.TimedeltaIndex([pd.Timedelta(hours=i * p['src_step_h']) for i in range(10)]).as_unit(p['src_unit'])
        tgt = pd.TimedeltaIndex([pd.Timedelta(hours=h) for h in p['tgt_offsets_h']]).as_unit(p['tgt_unit'])
    else:
        origin = pd.Timestamp('2000-01-01')
        src = pd.DatetimeIndex([origin + pd.Timedelta(hours=i * p['src_step_h']) for i in range(10)]).as_unit(p['src_unit'])
        tgt = pd.DatetimeIndex([origin + pd.Timedelta(hours=h) for h in p['tgt_offsets_h']]).as_unit(p['tgt_unit'])
    da = xr.DataArray(np.arange(10.0), coords={'time': src}, dims='time')
    da = da.assign_coords(time=da.time.astype(tgt.dtype))
    if api == 'da.interp':
        res = da.interp(time=tgt, method=method)
    elif api == 'ds.interp':
        res = xr.Dataset({'v': da}).interp(time=tgt, method=method)['v']
    elif api == 'da.interp_like':
        res = da.interp_like(xr.DataArray(np.zeros(len(tgt)), coords={'time': tgt}, dims='time'), method=method)
    else:
        res = xr.Dataset({'v': da}).interp_like(xr.DataArray(np.zeros(len(tgt)), coords={'time': tgt}, dims='time'), method=method)['v']
    return [None if np.isnan(v) else round(float(v), 6) for v in res.values]
