def applies(p):
    data = p['data']
    if not isinstance(data, (list, tuple)) or len(data) != 1:
        return False
    row = data[0]
    if not isinstance(row, (list, tuple)) or len(row) < 2:
        return False
    return not bool(p['rowvar'])


def workaround(p):
    import numpy as np

    x = np.array(p['data'], dtype=p['dtype'])
    rv = p['rowvar']
    if not bool(rv) and x.ndim == 2:
        x = x.T
        rv = True
    if p['fn'] == 'corrcoef':
        return np.corrcoef(x, rowvar=rv).tolist()
    kwargs = {'rowvar': rv, 'bias': p['bias']}
    if p['ddof'] is not None:
        kwargs['ddof'] = p['ddof']
    return np.cov(x, **kwargs).tolist()
