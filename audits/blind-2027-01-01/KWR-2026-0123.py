def applies(p):
    if p['on_key'] is not None:
        return False
    idx_key = p['index_key']
    return any(i == idx_key and c is None for i, c in zip(p['id'], p['cat']))


def workaround(p):
    import polars as pl
    on_dtype = p.get('on_dtype', 'str')
    multi_on = p.get('multi_on', False)
    str_cats = [None if c is None else (('true' if c else 'false') if on_dtype == 'bool' else str(c)) for c in p['cat']]
    existing = {c for c in str_cats if c is not None}
    placeholder = '__NULL_PLACEHOLDER__'
    while placeholder in existing:
        placeholder = placeholder + '_'
    filled_cats = [placeholder if c is None else c for c in str_cats]
    if multi_on:
        df = pl.DataFrame({'id': p['id'], 'c1': filled_cats, 'c2': ['p'] * len(p['id']), 'val': p['val']}, schema={'id': pl.String, 'c1': pl.String, 'c2': pl.String, 'val': pl.Int64})
        if p.get('lazy', False):
            pairs = list(dict.fromkeys(((c, 'p') for c in filled_cats)))
            on_df = pl.DataFrame({'c1': [x[0] for x in pairs], 'c2': [x[1] for x in pairs]}, schema={'c1': pl.String, 'c2': pl.String})
            out = df.lazy().pivot(on=['c1', 'c2'], on_columns=on_df, index='id', values='val', aggregate_function=p['agg'], maintain_order=True).collect()
        else:
            out = df.pivot(on=['c1', 'c2'], index='id', values='val', aggregate_function=p['agg'], maintain_order=True)
        ph_col = '{"%s","p"}' % placeholder
    else:
        df = pl.DataFrame({'id': p['id'], 'cat': filled_cats, 'val': p['val']}, schema={'id': pl.String, 'cat': pl.String, 'val': pl.Int64})
        if p.get('lazy', False):
            on_cols = pl.Series('cat', list(dict.fromkeys(filled_cats)), dtype=pl.String)
            out = df.lazy().pivot(on='cat', on_columns=on_cols, index='id', values='val', aggregate_function=p['agg'], maintain_order=True).collect()
        else:
            out = df.pivot(on='cat', index='id', values='val', aggregate_function=p['agg'], maintain_order=True)
        ph_col = placeholder
    if ph_col in out.columns:
        out = out.rename({ph_col: 'null'})
    on_key = p['on_key']
    if on_key is None:
        col = 'null'
    elif multi_on:
        if on_dtype == 'str':
            col = '{"%s","p"}' % on_key
        elif on_dtype == 'bool':
            col = '{%s,"p"}' % ('true' if on_key else 'false')
        else:
            col = '{%s,"p"}' % on_key
    else:
        col = ('true' if on_key else 'false') if on_dtype == 'bool' else str(on_key)
    ids = out['id'].to_list()
    value = out[col].to_list()[ids.index(p['index_key'])]
    return None if value is None else (float(value) if p['agg'] in ('mean', 'median') else int(value))
