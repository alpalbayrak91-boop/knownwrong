from datetime import date, datetime

EPOCH_DATE = date(1970, 1, 1)
EPOCH_DT = datetime(1970, 1, 1)
UNIT_SCALE = {'ms': 10**3, 'us': 10**6, 'ns': 10**9}
I64_MIN = -(2**63)
I64_MAX = 2**63 - 1


def applies(p):
    kind = p['kind']
    to_scale = UNIT_SCALE[p['to_unit']]
    if kind == 'date':
        factor = 86400 * to_scale
        for v in p['vals']:
            if v is None:
                continue
            ticks = (date(*v) - EPOCH_DATE).days
            if ticks * factor < I64_MIN or ticks * factor > I64_MAX:
                return True
        return False
    from_scale = UNIT_SCALE[p['from_unit']]
    if to_scale <= from_scale:
        return False
    factor = to_scale // from_scale
    if kind == 'datetime':
        for v in p['vals']:
            if v is None:
                continue
            delta = datetime(*v) - EPOCH_DT
            ticks = (delta.days * 86400 + delta.seconds) * from_scale + (delta.microseconds * from_scale) // 10**6
            if ticks * factor < I64_MIN or ticks * factor > I64_MAX:
                return True
        return False
    for v in p['vals']:
        if v is None:
            continue
        if v * factor < I64_MIN or v * factor > I64_MAX:
            return True
    return False


def workaround(p):
    from datetime import date, datetime
    import polars as pl
    scale = {'ms': 10**3, 'us': 10**6, 'ns': 10**9}
    kind = p['kind']
    if kind == 'date':
        vals = [None if v is None else date(*v) for v in p['vals']]
        s = pl.Series('x', vals, dtype=pl.Date)
        to_dt = pl.Datetime(p['to_unit'])
        factor = 86400 * scale[p['to_unit']]
    elif kind == 'datetime':
        vals = [None if v is None else datetime(*v) for v in p['vals']]
        s = pl.Series('x', vals, dtype=pl.Datetime(p['from_unit']))
        to_dt = pl.Datetime(p['to_unit'])
        factor = scale[p['to_unit']] // scale[p['from_unit']]
    else:
        s = pl.Series('x', p['vals'], dtype=pl.Int64).cast(pl.Duration(p['from_unit']))
        to_dt = pl.Duration(p['to_unit'])
        factor = scale[p['to_unit']] // scale[p['from_unit']]
    if factor > 1:
        lo = -(2**63 // factor)
        hi = (2**63 - 1) // factor
        ticks = pl.col('x').cast(pl.Int64)
        expr = pl.when((ticks >= lo) & (ticks <= hi)).then(pl.col('x').cast(to_dt, strict=False))
    else:
        expr = pl.col('x').cast(to_dt, strict=False)
    out = pl.DataFrame({'x': s}).select(expr.alias('x'))['x']
    if kind == 'duration':
        return out.cast(pl.Int64).to_list()
    return [None if v is None else v.isoformat() for v in out.to_list()]
