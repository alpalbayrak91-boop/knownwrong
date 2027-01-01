import math
import statistics


def _agg(vals, fn):
    clean = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if fn == 'count':
        return float(len(clean))
    if fn == 'nunique':
        return float(len(set(clean)))
    if not clean:
        return None
    if fn == 'sum':
        return float(sum(clean))
    if fn == 'mean':
        return float(sum(clean) / len(clean))
    if fn == 'median':
        return float(statistics.median(clean))
    if fn == 'min':
        return float(min(clean))
    if fn == 'max':
        return float(max(clean))
    if fn == 'std':
        return float(statistics.stdev(clean)) if len(clean) >= 2 else None
    if fn == 'var':
        return float(statistics.variance(clean)) if len(clean) >= 2 else None
    if fn == 'sem':
        return float(statistics.stdev(clean) / math.sqrt(len(clean))) if len(clean) >= 2 else None
    return None


def _close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _norm_val(v):
    if v is None:
        return None
    f = float(v)
    return None if math.isnan(f) else round(f, 9)


def _format_table(table):
    return {
        'columns': [str(c) for c in table.columns.tolist()],
        'values': [[_norm_val(v) for v in row] for row in table.values.tolist()],
    }


def applies(p):
    if p.get('use_index', False) or not p.get('margins', True):
        return False
    fn = p.get('aggfunc', 'count')
    if fn in ('sum', 'min', 'max'):
        return False
    ys, zs, ws = p['y'], p['z'], p['w']
    n_cols = p.get('n_cols', 2)
    for yk in sorted(set(ys)):
        raw_vals = [w for y, w in zip(ys, ws) if y == yk]
        raw_m = _agg(raw_vals, fn)
        if n_cols == 1:
            cell_v = _agg(raw_vals, fn)
            if cell_v is None:
                continue
            re_m = _agg([cell_v], fn)
        else:
            z_keys = sorted({z for y, z in zip(ys, zs) if y == yk})
            sub_cells = [_agg([w for y, z, w in zip(ys, zs, ws) if y == yk and z == zk], fn) for zk in z_keys]
            sub_cells = [c for c in sub_cells if c is not None]
            if not sub_cells:
                continue
            re_m = _agg(sub_cells, fn)
        if not _close(raw_m, re_m):
            return True
    return False


def workaround(p):
    import pandas as pd

    data = {'y': p['y'], 'z': p['z'], 'w': p['w']}
    if p.get('use_index'):
        data['x'] = p['x']
    df = pd.DataFrame(data)
    n_cols = p.get('n_cols', 2)
    cols = ['y'] if n_cols == 1 else ['y', 'z']
    fn = p.get('aggfunc', 'count')
    margins = p.get('margins', True)
    if p.get('use_index') or not margins:
        kw = {'columns': cols, 'values': 'w', 'aggfunc': fn, 'margins': margins}
        if p.get('use_index'):
            kw['index'] = 'x'
        table = df.pivot_table(**kw) if p.get('func', 'df.pivot_table') == 'df.pivot_table' else pd.pivot_table(df, **kw)
        return _format_table(table)
    base = df.pivot_table(index=None, columns=cols, values='w', aggfunc=fn, margins=False)
    margin = df.groupby('y')['w'].agg(fn)
    out_cols, out_vals = [], []
    for yk in sorted(set(p['y'])):
        if n_cols == 1:
            if yk in base.columns:
                v = float(base[yk].iloc[0])
                mv = float(margin.loc[yk])
                if not math.isnan(v):
                    out_cols.append(str(yk))
                    out_vals.append(round(v, 9))
                    out_cols.append('All')
                    out_vals.append(None if math.isnan(mv) else round(mv, 9))
        else:
            has_any = False
            z_keys = sorted({z for y, z in zip(p['y'], p['z']) if y == yk})
            for zk in z_keys:
                if (yk, zk) in base.columns:
                    v = float(base[(yk, zk)].iloc[0])
                    if not math.isnan(v):
                        out_cols.append(str((yk, zk)))
                        out_vals.append(round(v, 9))
                        has_any = True
            if has_any:
                mv = float(margin.loc[yk])
                if not math.isnan(mv):
                    out_cols.append(str((yk, 'All')))
                    out_vals.append(round(mv, 9))
    return {'columns': out_cols, 'values': [out_vals]}
