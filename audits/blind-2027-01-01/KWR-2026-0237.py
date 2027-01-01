def _make_values(p):
    n, n_long = p['n'], p.get('n_long', 0)
    vals = [f'v{i}' for i in range(n - n_long)] + [f'long_string_value_{i:03d}' for i in range(n_long)]
    return ([None] + vals) if p.get('has_null') else vals


def applies(p):
    if not p['pushdown']:
        return False
    if p.get('has_null'):
        return False
    if p['n'] <= 128:
        return False
    lens = [len(t.encode('utf-8')) for t in p['targets']]
    for k in range(1, 5):
        if len(lens) > k and all(length <= 12 for length in lens[:k]):
            if k == 4 or lens[k] > 12:
                return True
    return False


def workaround(p):
    import os
    import tempfile
    import polars as pl
    vals, targets = _make_values(p), list(p['targets'])
    if p['binary']:
        vals = [v.encode() if v is not None else None for v in vals]
        targets = [t.encode() for t in targets]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'data.parquet')
        pl.DataFrame({'id': vals}).write_parquet(path)
        out = pl.scan_parquet(path).filter(pl.col('id').is_in(targets)).collect(predicate_pushdown=False)
        res = out['id'].to_list()
        return sorted([v.decode() if isinstance(v, bytes) else v for v in res] if p['binary'] else res)
