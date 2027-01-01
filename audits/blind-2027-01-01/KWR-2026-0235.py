def _encode_flag(vals, dtype):
    if dtype == 'str':
        return [{0: 'a', 1: 'b', 99: 'z'}[v] for v in vals]
    return [float(v) for v in vals] if dtype == 'f64' else vals


def applies(p):
    dtype_name = p.get('dtype', 'i32')
    lflag = _encode_flag(p['left']['flag'], dtype_name)
    rflag = _encode_flag(p['right']['flag'], dtype_name)
    lit_val = _encode_flag([p['literal']], dtype_name)[0]
    mode = p.get('mode', 'join_where')
    if mode == 'join_lit_both':
        return len(lflag) > 0 and len(rflag) > 0 and (len(lflag) >= 2 or len(rflag) >= 2)
    if mode == 'join_lit_right':
        return len(rflag) >= 2 and any(v == lit_val for v in lflag)
    if mode == 'join_lit_left':
        return len(lflag) >= 2 and any(v == lit_val for v in rflag)
    if p['op'] != 'eq':
        return False
    use_ineq = p.get('use_ineq', True)
    lval = p['left']['value_left']
    rval = p['right']['value_right']
    for i in range(1, len(lflag)):
        for j in range(len(rflag)):
            if rflag[j] == lit_val and (not use_ineq or lval[i] > rval[j]):
                return True
    return False


def workaround(p):
    import polars as pl
    dtype_name = p.get('dtype', 'i32')
    pl_dtype = {'i32': pl.Int32, 'i64': pl.Int64, 'f64': pl.Float64, 'str': pl.String}[dtype_name]
    ldata = dict(p['left'], flag=_encode_flag(p['left']['flag'], dtype_name))
    rdata = dict(p['right'], flag=_encode_flag(p['right']['flag'], dtype_name))
    lit_val = _encode_flag([p['literal']], dtype_name)[0]
    left = pl.DataFrame(ldata).with_columns(pl.col('flag').cast(pl_dtype))
    right = pl.DataFrame(rdata).with_columns(pl.col('flag').cast(pl_dtype))
    mode = p.get('mode', 'join_where')
    lazy = p.get('lazy', False)
    lit_expr = pl.lit(lit_val, dtype=pl_dtype)
    if mode == 'join_lit_both':
        left = left.with_columns(lit_expr.alias('lit'))
        right = right.with_columns(lit_expr.alias('lit'))
        out = left.lazy().join(right.lazy(), left_on='lit', right_on='lit').collect() if lazy else left.join(right, left_on='lit', right_on='lit')
    elif mode == 'join_lit_right':
        right = right.with_columns(lit_expr.alias('lit'))
        out = left.lazy().join(right.lazy(), left_on='flag', right_on='lit').collect() if lazy else left.join(right, left_on='flag', right_on='lit')
    elif mode == 'join_lit_left':
        left = left.with_columns(lit_expr.alias('lit'))
        out = left.lazy().join(right.lazy(), left_on='lit', right_on='flag').collect() if lazy else left.join(right, left_on='lit', right_on='flag')
    else:
        left = left.with_columns(lit_expr.alias('lit'))
        flag_right = pl.col('flag_right').cast(pl_dtype)
        if p['op'] == 'eq_missing':
            cond = flag_right.eq_missing(pl.col('lit'))
        else:
            cond = flag_right == pl.col('lit')
        preds = [cond]
        if p.get('use_ineq', True):
            preds.insert(0, pl.col('value_left') > pl.col('value_right'))
        out = left.lazy().join_where(right.lazy(), *preds).collect() if lazy else left.join_where(right, *preds)
    return [list(pair) for pair in sorted(zip(out['id'].to_list(), out['id_right'].to_list()))]
