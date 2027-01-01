def _shape(obj):
    s = []
    cur = obj
    while isinstance(cur, (list, tuple)):
        s.append(len(cur))
        if len(cur) == 0:
            break
        cur = cur[0]
    return tuple(s)


def _broadcast_batch_size(sa, sb):
    ba, bb = sa[:-2], sb[:-2]
    mlen = max(len(ba), len(bb))
    ba = (1,) * (mlen - len(ba)) + ba
    bb = (1,) * (mlen - len(bb)) + bb
    prod = 1
    for x, y in zip(ba, bb):
        prod *= max(x, y)
    return prod


def applies(p):
    if p['dtype'] not in ('float32', 'float64', 'complex64', 'complex128'):
        return False
    sa = _shape(p['a'])
    sb = _shape(p['b'])
    if len(sa) < 2 or len(sb) < 2:
        return False
    m, k, n = sa[-2], sa[-1], sb[-1]
    if m < 2 or k < 2 or n < 2:
        return False
    out_kind = p['out_kind']
    order = p['order']
    if out_kind == 'F_strided':
        return True
    is_f_out = out_kind == 'F' or (
        out_kind is None and (order == 'F' or (order == 'A' and bool(p['f_inputs'])))
    )
    return _broadcast_batch_size(sa, sb) > 1 and is_f_out


def workaround(p):
    import numpy as np

    dt = getattr(np, p['dtype'])
    a, b = np.array(p['a'], dtype=dt), np.array(p['b'], dtype=dt)
    res = np.matmul(a, b)
    out_kind = p['out_kind']
    order = p['order']
    if out_kind in ('F', 'F_strided') or (
        out_kind is None and (order == 'F' or (order == 'A' and p['f_inputs']))
    ):
        res = np.asfortranarray(res)
    return res.tolist()
