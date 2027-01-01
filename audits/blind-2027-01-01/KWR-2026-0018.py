from datetime import datetime, timedelta


def _times(p):
    t0 = datetime.strptime(p['start'], '%Y-%m-%d %H:%M')
    src = [t0 + timedelta(hours=p['step_h'] * i) for i in range(len(p['values']))]
    last = src[-1]
    grid = []
    step_s = p['grid_h'] * 3600
    if p.get('index_type') == 'timedelta':
        t = t0
    else:
        day0 = datetime(t0.year, t0.month, t0.day)
        offset_s = int((t0 - day0).total_seconds()) % step_s
        t = t0 - timedelta(seconds=offset_s)
    while t <= last:
        grid.append(t)
        t += timedelta(seconds=step_s)
    return (src, grid)


def applies(p):
    src, grid = _times(p)
    src_set = set(src)
    grid_set = set(grid)
    off_grid = any(t not in grid_set for t in src)
    missing_grid = any(t not in src_set for t in grid)
    return off_grid and missing_grid


def workaround(p):
    import pandas as pd

    src, grid = _times(p)
    if p.get('index_type') == 'timedelta':
        idx = pd.TimedeltaIndex([t - src[0] for t in src])
        grid_idx = pd.TimedeltaIndex([t - src[0] for t in grid])
    else:
        idx = pd.DatetimeIndex(src)
        grid_idx = pd.DatetimeIndex(grid)
    s = pd.Series(p['values'], index=idx, dtype='float64')
    obj = s.to_frame('v') if p.get('kind') == 'frame' else s
    union_idx = obj.index.union(grid_idx)
    out = obj.reindex(union_idx).interpolate(method=p['method']).reindex(grid_idx)
    ser = out['v'] if p.get('kind') == 'frame' else out
    return [None if v != v else float(v) for v in ser.tolist()]
