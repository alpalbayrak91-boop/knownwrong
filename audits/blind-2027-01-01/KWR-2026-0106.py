import csv
import io


def applies(p):
    if p['usecols'] is None or p['parse_dates'] is None:
        return False
    delim = '\t' if p['func'] == 'read_table' else ','
    rows = list(csv.reader(io.StringIO(p['text']), delimiter=delim))
    if not rows:
        return False
    if p['has_header']:
        all_cols = rows[0]
        data_rows = rows[1:]
    else:
        all_cols = list(p['names'])
        data_rows = rows
    orig_idx = {c: i for i, c in enumerate(all_cols)}
    usecols = p['usecols']
    if all(isinstance(u, int) for u in usecols):
        kept_indices = sorted(usecols)
    else:
        kept_indices = sorted(orig_idx[u] for u in usecols)
    kept_cols = [all_cols[i] for i in kept_indices]
    post_idx = {c: j for j, c in enumerate(kept_cols)}
    pd_arg = p['parse_dates']
    date_post_indices = set()
    if isinstance(pd_arg, dict):
        for v in pd_arg.values():
            for c in v:
                date_post_indices.add(post_idx[c] if isinstance(c, str) else c)
    else:
        for item in pd_arg:
            if isinstance(item, (list, tuple)):
                for c in item:
                    date_post_indices.add(post_idx[c] if isinstance(c, str) else c)
            else:
                date_post_indices.add(post_idx[item] if isinstance(item, str) else item)
    val_col = p['value_col']
    if val_col not in orig_idx:
        return False
    val_orig = orig_idx[val_col]
    if val_orig not in kept_indices or val_orig not in date_post_indices:
        return False
    dec = p['decimal']
    thou = p['thousands']
    for row in data_rows:
        if val_orig < len(row):
            cell = row[val_orig]
            if (dec != '.' and dec in cell) or (thou is not None and thou in cell):
                return True
    return False


def workaround(p):
    import io
    import pandas as pd
    kwargs = {'engine': 'python', 'dtype': {p['value_col']: str}}
    if not p['has_header']:
        kwargs['names'] = p['names']
        kwargs['header'] = None
    if p['usecols'] is not None:
        kwargs['usecols'] = p['usecols']
    if p['parse_dates'] is not None:
        kwargs['parse_dates'] = p['parse_dates']
    fn = getattr(pd, p['func'])
    df = fn(io.StringIO(p['text']), **kwargs)
    s = df[p['value_col']]
    if p['thousands'] is not None:
        s = s.str.replace(p['thousands'], '', regex=False)
    if p['decimal'] != '.':
        s = s.str.replace(p['decimal'], '.', regex=False)
    s = pd.to_numeric(s)
    val = s.tolist()[0]
    return val if isinstance(val, str) else round(float(val), 6)
