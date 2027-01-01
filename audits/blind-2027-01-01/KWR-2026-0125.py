def applies(p):
    sort_input = p.get('sort_input', 'asc')
    if sort_input not in ('asc', 'desc'):
        return False
    op = p['op']
    if op not in ('slice', 'tail'):
        return False
    if op == 'slice' and p['offset'] == 0:
        return False
    vals = sorted(p['values'], reverse=(sort_input == 'desc'))
    out = []
    if op == 'slice':
        off = p['offset']
        length = p['length']
        for v in vals:
            if v is None:
                out.append(None)
            elif off < 0 and len(v) + off < 0:
                if length is None:
                    out.append(v)
                else:
                    end = len(v) + off + length
                    out.append('' if end <= 0 else v[:end])
            else:
                start = off if off >= 0 else len(v) + off
                if length is None:
                    out.append(v[start:])
                elif length >= 0:
                    out.append(v[start:start + length])
                else:
                    out.append('')
    else:
        length = p['length']
        for v in vals:
            if v is None:
                out.append(None)
            elif length <= 0:
                out.append('')
            else:
                out.append(v[-length:])
    if not out:
        return False
    non_null = [v for v in out if v is not None]
    agg = p['agg']
    if agg in ('min', 'arg_min'):
        if not non_null:
            return False
        stale = out[0] if sort_input == 'asc' else out[-1]
        return stale != min(non_null)
    if agg in ('max', 'arg_max'):
        if not non_null:
            return False
        stale = out[-1] if sort_input == 'asc' else out[0]
        return stale != max(non_null)
    if agg == 'is_sorted':
        if sort_input == 'asc':
            actual = all(non_null[i] <= non_null[i + 1] for i in range(len(non_null) - 1))
        else:
            actual = all(non_null[i] >= non_null[i + 1] for i in range(len(non_null) - 1))
        return not actual
    stale = out if sort_input == 'asc' else list(reversed(out))
    actual = [None] * (len(out) - len(non_null)) + sorted(non_null)
    return stale != actual


def workaround(p):
    import polars as pl
    s = pl.Series('a', p['values'], dtype=pl.String)
    sort_input = p.get('sort_input', 'asc')
    if sort_input == 'asc':
        s = s.sort(descending=False)
    elif sort_input == 'desc':
        s = s.sort(descending=True)
    if p['op'] == 'slice':
        s = s.str.slice(p['offset']) if p['length'] is None else s.str.slice(p['offset'], p['length'])
    elif p['op'] == 'tail':
        s = s.str.tail(p['length'])
    else:
        s = s.str.head(p['length'])
    s = pl.Series(s.name, s.to_list(), dtype=pl.String)
    agg = p['agg']
    if agg == 'min':
        return s.min()
    if agg == 'max':
        return s.max()
    if agg == 'arg_min':
        idx = s.arg_min()
        return None if idx is None else s[idx]
    if agg == 'arg_max':
        idx = s.arg_max()
        return None if idx is None else s[idx]
    if agg == 'is_sorted':
        return s.is_sorted(descending=sort_input == 'desc')
    return s.sort().to_list()
